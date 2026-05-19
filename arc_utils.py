"""I/O utilities — DO NOT MODIFY (validator expects specific behavior)."""
from __future__ import annotations
import json
from pathlib import Path


def load_input_data(input_dir: str) -> dict:
    input_path = Path(input_dir) / "miner_current_dataset.json"
    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")
    return json.loads(input_path.read_text())


def save_output_data(results: dict, output_dir: str) -> None:
    out = Path(output_dir) / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"Results saved to {out}")
