"""
ARC-AGI-2 Solver — hybrid rule-based + LLM approach.

Strategy:
  1. Geometric/color rule-based (exact → instant win).
  2. Output-size prediction + constrained LLM.
  3. 5 LLM attempts with majority vote.
  4. Fallback: identity.
"""
from __future__ import annotations
import json, re
from collections import Counter
from typing import Optional

Grid = list[list[int]]

COLOR_NAMES = {0:"black",1:"blue",2:"red",3:"green",4:"yellow",
               5:"grey",6:"pink",7:"orange",8:"azure",9:"maroon"}

# ──────────────────────────────────────────
# Rule-based transforms
# ──────────────────────────────────────────

def _rot90(g):  return [list(r) for r in zip(*g[::-1])]
def _fliph(g):  return [r[::-1] for r in g]
def _flipv(g):  return g[::-1]
def _transp(g): return [list(r) for r in zip(*g)]
def _ident(g):  return [r[:] for r in g]

TRANSFORMS = [
    _ident,
    _rot90,
    lambda g: _rot90(_rot90(g)),
    lambda g: _rot90(_rot90(_rot90(g))),
    _fliph, _flipv, _transp,
    lambda g: _fliph(_transp(g)),
]

def _color_map(g, m): return [[m.get(c,c) for c in r] for r in g]

def _find_cmap(src, dst):
    if len(src)!=len(dst): return None
    m={}
    for r1,r2 in zip(src,dst):
        if len(r1)!=len(r2): return None
        for a,b in zip(r1,r2):
            if a in m:
                if m[a]!=b: return None
            else: m[a]=b
    return m

def _eq(a,b):
    return len(a)==len(b) and all(len(ra)==len(rb) and ra==rb for ra,rb in zip(a,b))

def _try_rules(train, test_in):
    for tf in TRANSFORMS:
        if all(_eq(tf(ex["input"]), ex["output"]) for ex in train):
            return tf(test_in)
    # pure color map
    maps=[_find_cmap(ex["input"],ex["output"]) for ex in train]
    if all(m is not None for m in maps) and len(set(json.dumps(m,sort_keys=True) for m in maps))==1:
        return _color_map(test_in, maps[0])
    # transform + color map
    for tf in TRANSFORMS[1:]:
        maps=[_find_cmap(tf(ex["input"]),ex["output"]) for ex in train]
        if all(m is not None for m in maps) and len(set(json.dumps(m,sort_keys=True) for m in maps))==1:
            return _color_map(tf(test_in), maps[0])
    return None

# ──────────────────────────────────────────
# Output-size prediction
# ──────────────────────────────────────────

def _predict_output_size(train, test_in):
    in_sizes  = [(len(ex["input"]),    len(ex["input"][0]))    for ex in train]
    out_sizes = [(len(ex["output"]),   len(ex["output"][0]))   for ex in train]
    # constant output size?
    if len(set(out_sizes))==1:
        return out_sizes[0]
    # same as input?
    if all(i==o for i,o in zip(in_sizes,out_sizes)):
        return (len(test_in), len(test_in[0]))
    # scale ratio?
    ratios=[(o[0]/i[0], o[1]/i[1]) for i,o in zip(in_sizes,out_sizes) if i[0] and i[1]]
    if ratios and len(set(ratios))==1:
        rh,rw=ratios[0]
        return (round(len(test_in)*rh), round(len(test_in[0])*rw))
    return None

# ──────────────────────────────────────────
# LLM helpers
# ──────────────────────────────────────────

def _grid_to_text(g):
    return "\n".join(" ".join(str(c) for c in r) for r in g)

def _grid_to_color(g):
    return "\n".join(" ".join(COLOR_NAMES[c] for c in r) for r in g)

def _build_prompt(train, test_in, out_size=None):
    lines = [
        "Solve this ARC-AGI-2 puzzle. Cells are integers 0-9 with color names: "
        + ", ".join(f"{k}={v}" for k,v in COLOR_NAMES.items()) + ".",
        "Analyze the transformation pattern from examples, then predict the test output.",
        "",
    ]
    for i, ex in enumerate(train):
        lines += [
            f"## Example {i+1}",
            f"Input ({len(ex['input'])}x{len(ex['input'][0])}):",
            _grid_to_text(ex["input"]),
            f"Output ({len(ex['output'])}x{len(ex['output'][0])}):",
            _grid_to_text(ex["output"]), "",
        ]
    lines += [
        f"## Test Input ({len(test_in)}x{len(test_in[0])}):",
        _grid_to_text(test_in), "",
    ]
    if out_size:
        lines.append(f"Expected output size: {out_size[0]} rows × {out_size[1]} cols.")
    lines += [
        "Step 1: Describe the transformation rule precisely.",
        "Step 2: Apply it to the test input.",
        "Step 3: Output ONLY the grid inside <output> tags, one row per line, space-separated integers.",
        "Example: <output>\n1 2 3\n4 5 6\n</output>",
    ]
    return "\n".join(lines)

def _parse(text):
    m = re.search(r"<output>(.*?)</output>", text, re.DOTALL|re.IGNORECASE)
    raw = m.group(1).strip() if m else text.strip()
    grid=[]
    for line in raw.splitlines():
        nums = re.findall(r"\d+", line)
        if not nums: continue
        row=[int(n) for n in nums]
        if any(v>9 for v in row): return None
        grid.append(row)
    if not grid: return None
    w=len(grid[0])
    if any(len(r)!=w for r in grid): return None
    return grid

def _valid(g):
    if not g or len(g)>30 or not g[0] or len(g[0])>30: return False
    w=len(g[0])
    return all(len(r)==w and all(0<=v<=9 for v in r) for r in g)

def _vote(cands):
    valid=[c for c in cands if _valid(c)]
    if not valid: return None
    best=Counter(json.dumps(g) for g in valid).most_common(1)[0][0]
    return json.loads(best)

# ──────────────────────────────────────────
# Solver
# ──────────────────────────────────────────

class ARCSolver:
    def __init__(self, use_vllm=True, vllm_url="http://vllm-container:8000/v1"):
        self._use_vllm = use_vllm
        self._url = vllm_url
        self._client = None
        self._model = None
        if use_vllm:
            self._connect()

    def _connect(self):
        try:
            from openai import OpenAI
            c = OpenAI(base_url=self._url, api_key="EMPTY")
            models = c.models.list()
            if models.data:
                self._client = c
                self._model = models.data[0].id
                print(f"vLLM ready: {self._model}")
            else:
                print("vLLM connected, no model loaded")
        except Exception as e:
            print(f"vLLM unavailable: {e}")

    def _ask(self, prompt, temp=0.3, max_tok=3000):
        if not self._client: return None
        try:
            r = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role":"user","content":prompt}],
                temperature=temp,
                max_tokens=max_tok,
            )
            return _parse(r.choices[0].message.content or "")
        except Exception as e:
            print(f"LLM error: {e}")
            return None

    def solve(self, train_examples, test_input):
        # 1. Rules
        r = _try_rules(train_examples, test_input)
        if r and _valid(r):
            return r

        # 2. Predict output size
        out_size = _predict_output_size(train_examples, test_input)

        # 3. LLM × 5 with voting
        prompt = _build_prompt(train_examples, test_input, out_size)
        cands = []
        # First attempt: temperature 0 (deterministic)
        c0 = self._ask(prompt, temp=0.0)
        if c0: cands.append(c0)
        # 4 more with temperature 0.4
        for _ in range(4):
            c = self._ask(prompt, temp=0.4)
            if c: cands.append(c)

        # Filter by predicted size if known
        if out_size and cands:
            sized = [c for c in cands if len(c)==out_size[0] and len(c[0])==out_size[1]]
            if sized: cands = sized

        winner = _vote(cands)
        if winner: return winner

        # 4. Fallback: identity
        return [r[:] for r in test_input]
