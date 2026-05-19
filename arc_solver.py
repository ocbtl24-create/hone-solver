"""
ARC-AGI-2 Solver — hybrid rule-based + LLM approach.

Strategy:
  1. Try every geometric/color rule (exact match → done).
  2. If rule-based fails, use LLM with chain-of-thought prompting.
  3. Run LLM N times, take majority vote over valid candidates.
"""
from __future__ import annotations
import json
import re
from collections import Counter
from typing import Optional

Grid = list[list[int]]


# ──────────────────────────────────────────
# Rule-based transforms
# ──────────────────────────────────────────

def _rot90(g: Grid) -> Grid:
    return [list(row) for row in zip(*g[::-1])]

def _fliph(g: Grid) -> Grid:
    return [row[::-1] for row in g]

def _flipv(g: Grid) -> Grid:
    return g[::-1]

def _transpose(g: Grid) -> Grid:
    return [list(row) for row in zip(*g)]

def _identity(g: Grid) -> Grid:
    return [row[:] for row in g]

SINGLE_TRANSFORMS = [
    _identity,
    _rot90,
    lambda g: _rot90(_rot90(g)),
    lambda g: _rot90(_rot90(_rot90(g))),
    _fliph,
    _flipv,
    _transpose,
    lambda g: _fliph(_transpose(g)),
]

def _color_map(g: Grid, mapping: dict[int, int]) -> Grid:
    return [[mapping.get(c, c) for c in row] for row in g]

def _find_color_mapping(src: Grid, dst: Grid) -> Optional[dict[int, int]]:
    if len(src) != len(dst) or any(len(r1) != len(r2) for r1, r2 in zip(src, dst)):
        return None
    mapping: dict[int, int] = {}
    for r1, r2 in zip(src, dst):
        for a, b in zip(r1, r2):
            if a in mapping:
                if mapping[a] != b:
                    return None
            else:
                mapping[a] = b
    return mapping

def _grids_equal(a: Grid, b: Grid) -> bool:
    return len(a) == len(b) and all(
        len(ra) == len(rb) and all(x == y for x, y in zip(ra, rb))
        for ra, rb in zip(a, b)
    )

def _try_rules(train: list[dict], test_in: Grid) -> Optional[Grid]:
    for tf in SINGLE_TRANSFORMS:
        consistent = True
        for ex in train:
            pred = tf(ex["input"])
            if not _grids_equal(pred, ex["output"]):
                consistent = False
                break
        if consistent:
            return tf(test_in)

    # Color-mapping
    mappings = []
    for ex in train:
        m = _find_color_mapping(ex["input"], ex["output"])
        if m is None:
            mappings = None
            break
        mappings.append(m)

    if mappings is not None and mappings:
        # All examples must agree on the mapping
        ref = mappings[0]
        if all(m == ref for m in mappings):
            return _color_map(test_in, ref)

    # Transform + color
    for tf in SINGLE_TRANSFORMS[1:]:
        mappings2 = []
        ok = True
        for ex in train:
            m = _find_color_mapping(tf(ex["input"]), ex["output"])
            if m is None:
                ok = False
                break
            mappings2.append(m)
        if ok and mappings2:
            ref = mappings2[0]
            if all(m == ref for m in mappings2):
                return _color_map(tf(test_in), ref)

    return None


# ──────────────────────────────────────────
# LLM helpers
# ──────────────────────────────────────────

def _grid_to_text(g: Grid) -> str:
    return "\n".join(" ".join(map(str, row)) for row in g)

def _build_prompt(train: list[dict], test_in: Grid) -> str:
    lines = [
        "You are solving an ARC-AGI-2 puzzle. Each cell is an integer 0-9.",
        "Study the input→output pattern from the training examples, then predict the output for the test input.",
        "",
    ]
    for i, ex in enumerate(train):
        lines.append(f"### Example {i+1}")
        lines.append("Input:")
        lines.append(_grid_to_text(ex["input"]))
        lines.append("Output:")
        lines.append(_grid_to_text(ex["output"]))
        lines.append("")

    lines.append("### Test")
    lines.append("Input:")
    lines.append(_grid_to_text(test_in))
    lines.append("")
    lines.append(
        "First reason step-by-step about the transformation rule. "
        "Then output ONLY the predicted grid inside <output> tags, "
        "one row per line, integers separated by spaces. Example:\n"
        "<output>\n1 2 3\n4 5 6\n</output>"
    )
    return "\n".join(lines)

def _parse_grid_from_text(text: str) -> Optional[Grid]:
    m = re.search(r"<output>(.*?)</output>", text, re.DOTALL | re.IGNORECASE)
    raw = m.group(1).strip() if m else text.strip()

    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    grid: Grid = []
    for line in lines:
        nums = re.findall(r"\d+", line)
        if not nums:
            continue
        row = [int(n) for n in nums]
        if any(v > 9 for v in row):
            return None
        grid.append(row)

    if not grid:
        return None
    w = len(grid[0])
    if any(len(r) != w for r in grid):
        return None
    return grid

def _is_valid(g: Optional[Grid]) -> bool:
    if not g:
        return False
    if len(g) > 30 or len(g[0]) > 30:
        return False
    w = len(g[0])
    return all(len(r) == w and all(0 <= v <= 9 for v in r) for r in g)

def _grid_key(g: Grid) -> str:
    return json.dumps(g)

def _majority_vote(candidates: list[Grid]) -> Optional[Grid]:
    valid = [c for c in candidates if _is_valid(c)]
    if not valid:
        return None
    c = Counter(_grid_key(g) for g in valid)
    best = c.most_common(1)[0][0]
    return json.loads(best)


# ──────────────────────────────────────────
# Solver class
# ──────────────────────────────────────────

class ARCSolver:
    """
    Hybrid solver:
      - Rule-based first (fast, exact)
      - LLM (vLLM or fallback) with majority voting
    """

    def __init__(self, use_vllm: bool = True, vllm_url: str = "http://vllm-container:8000/v1"):
        self._use_vllm = use_vllm
        self._vllm_url = vllm_url
        self._client = None
        self._model: Optional[str] = None

        if use_vllm:
            self._init_vllm()

    def _init_vllm(self) -> None:
        try:
            from openai import OpenAI
            self._client = OpenAI(base_url=self._vllm_url, api_key="EMPTY")
            models = self._client.models.list()
            self._model = models.data[0].id if models.data else None
            if self._model:
                print(f"Connected to vLLM, model: {self._model}")
            else:
                print("vLLM connected but no model loaded.")
        except Exception as e:
            print(f"vLLM unavailable ({e}), using rule-based only.")
            self._client = None
            self._model = None

    def _llm_predict(self, prompt: str, n: int = 1) -> list[Optional[Grid]]:
        if not self._client or not self._model:
            return []
        results = []
        for _ in range(n):
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=2048,
                )
                text = resp.choices[0].message.content or ""
                results.append(_parse_grid_from_text(text))
            except Exception as e:
                print(f"LLM call failed: {e}")
                results.append(None)
        return results

    def solve(self, train_examples: list[dict], test_input: Grid) -> Grid:
        # 1. Rule-based
        rule_result = _try_rules(train_examples, test_input)
        if rule_result is not None and _is_valid(rule_result):
            return rule_result

        # 2. LLM with voting (3 attempts)
        prompt = _build_prompt(train_examples, test_input)
        candidates = self._llm_predict(prompt, n=3)
        voted = _majority_vote([c for c in candidates if c])
        if voted is not None:
            return voted

        # 3. Single LLM attempt without voting
        solo = self._llm_predict(prompt, n=1)
        if solo and _is_valid(solo[0]):
            return solo[0]

        # 4. Fallback: return test_input unchanged
        return [row[:] for row in test_input]
