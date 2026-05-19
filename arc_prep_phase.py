"""
Prep phase — internet ENABLED.
Downloads the model weights to /app/models before inference.
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path

MODEL_ID   = os.getenv("VLLM_MODEL", "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B")
CACHE_DIR  = Path(os.getenv("HF_HOME", "/app/models"))
MIN_FILES  = 10


def download_model_with_retry(model_id: str, cache_dir: Path) -> None:
    from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
    import requests

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=4, max=60),
        retry=retry_if_exception_type((Exception,)),
        reraise=True,
    )
    def _download():
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=model_id,
            cache_dir=str(cache_dir),
            ignore_patterns=["*.pt", "original/*"],
        )

    existing = list(cache_dir.rglob("*")) if cache_dir.exists() else []
    files = [f for f in existing if f.is_file()]
    if len(files) >= MIN_FILES:
        print(f"Model already cached ({len(files)} files), skipping download.")
        return

    print(f"Downloading {model_id} to {cache_dir} ...")
    _download()
    print("Download complete.")


def run_prep_phase(input_dir: str = "", output_dir: str = "") -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    download_model_with_retry(MODEL_ID, CACHE_DIR)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="")
    p.add_argument("--output", default="")
    args = p.parse_args()
    try:
        run_prep_phase(args.input, args.output)
        sys.exit(0)
    except Exception as e:
        print(f"Prep phase failed: {e}", file=sys.stderr)
        sys.exit(1)
