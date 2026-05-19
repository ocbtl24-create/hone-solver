"""
Hone SN5 Miner Server - runs on M1 Mac
Serves /info endpoint; actual ARC solving happens on validator's H200.
"""
from __future__ import annotations
import os
import json
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
from loguru import logger

WALLET_NAME    = os.getenv("WALLET_NAME", "default")
WALLET_HOTKEY  = os.getenv("WALLET_HOTKEY", "miner")
WALLET_PATH    = os.getenv("WALLET_PATH", str(Path.home() / ".bittensor/wallets"))
MINER_PORT     = int(os.getenv("MINER_PORT", "8091"))
MINER_HOST     = os.getenv("MINER_HOST", "0.0.0.0")

REPO_URL       = os.getenv("MINER_REPO_URL", "")
REPO_BRANCH    = os.getenv("MINER_REPO_BRANCH", "main")
WEIGHT_CLASS   = os.getenv("MINER_WEIGHT_CLASS", "1xH200")
USE_VLLM       = os.getenv("MINER_USE_VLLM", "true").lower() == "true"
VLLM_MODEL     = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-7B-Instruct")
VLLM_DTYPE     = os.getenv("VLLM_DTYPE", "half")
VLLM_MEM_UTIL  = float(os.getenv("VLLM_GPU_MEMORY_UTIL", "0.85"))
VLLM_MAX_LEN   = int(os.getenv("VLLM_MAX_MODEL_LEN", "16000"))

VERSION = "1.0.0"

def load_hotkey() -> str:
    # Prefer explicit env var (for cloud deployments without wallet files)
    if os.getenv("MINER_HOTKEY_SS58"):
        return os.getenv("MINER_HOTKEY_SS58")
    hotkey_path = Path(WALLET_PATH).expanduser() / WALLET_NAME / "hotkeys" / WALLET_HOTKEY
    try:
        data = json.loads(hotkey_path.read_text())
        return data.get("ss58Address", "")
    except Exception as e:
        logger.warning(f"Could not load hotkey from {hotkey_path}: {e}")
        return ""

app = FastAPI(title="Hone Miner", version=VERSION)
HOTKEY = load_hotkey()
START_TIME = time.time()

logger.info(f"Miner hotkey: {HOTKEY}")
logger.info(f"Solver repo: {REPO_URL}@{REPO_BRANCH}")


@app.get("/health")
async def health():
    return {"status": "ok", "uptime_seconds": int(time.time() - START_TIME)}


@app.get("/info")
async def info():
    if not REPO_URL:
        return JSONResponse(
            status_code=503,
            content={"error": "MINER_REPO_URL not set in .env"},
        )
    return {
        "repo_url":    REPO_URL,
        "repo_branch": REPO_BRANCH,
        "weight_class": WEIGHT_CLASS,
        "use_vllm": USE_VLLM,
        "vllm_config": {
            "model":                  VLLM_MODEL,
            "dtype":                  VLLM_DTYPE,
            "gpu_memory_utilization": VLLM_MEM_UTIL,
            "max_model_len":          VLLM_MAX_LEN,
        },
        "version": VERSION,
        "hotkey":  HOTKEY,
    }


if __name__ == "__main__":
    logger.info(f"Starting on {MINER_HOST}:{MINER_PORT}")
    uvicorn.run(app, host=MINER_HOST, port=MINER_PORT)
