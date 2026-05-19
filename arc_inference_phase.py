"""
Inference phase — internet DISABLED.
Reads /input/miner_current_dataset.json, writes /output/results.json.
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from arc_solver import ARCSolver
from arc_utils import load_input_data, save_output_data

USE_VLLM  = os.getenv("MINER_USE_VLLM", "true").lower() == "true"
VLLM_URL  = "http://vllm-container:8000/v1"


def run_inference_phase(input_dir: str, output_dir: str) -> None:
    data   = load_input_data(input_dir)
    tasks  = data.get("tasks", [])
    solver = ARCSolver(use_vllm=USE_VLLM, vllm_url=VLLM_URL)

    predictions = []
    total = len(tasks)
    t0 = time.time()

    for i, task in enumerate(tasks):
        th = task.get("task_hash", str(i))
        try:
            pred = solver.solve(task["train_examples"], task["test_input"])
            predictions.append({
                "problem_index":   i,
                "task_hash":       th,
                "predicted_output": pred,
            })
            print(f"[{i+1}/{total}] {th}: solved in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"[{i+1}/{total}] {th}: ERROR {e}")
            predictions.append({
                "problem_index":   i,
                "task_hash":       th,
                "predicted_output": task.get("test_input", []),
            })

    results = {
        "phase":       "inference",
        "status":      "success",
        "predictions": predictions,
        "elapsed_s":   round(time.time() - t0, 2),
    }
    save_output_data(results, output_dir)
    print(f"Done: {total} tasks in {results['elapsed_s']}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    try:
        run_inference_phase(args.input, args.output)
        sys.exit(0)
    except Exception as e:
        print(f"Inference phase failed: {e}", file=sys.stderr)
        sys.exit(1)
