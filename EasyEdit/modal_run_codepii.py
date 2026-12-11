import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "pme-codepii-a10g"
app = modal.App(APP_NAME)

EASYEDIT_DIR = Path(__file__).resolve().parent
CODEPII_DATA_DIR = EASYEDIT_DIR.parent / "codepii_data"

cache_vol = modal.Volume.from_name("pme-codepii-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("pme-codepii-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=4.40.0,<4.50.0",
        "datasets>=2.18.0,<4.0.0",
        "accelerate",
        "peft",
        "higher",
        "einops",
        "hydra-core",
        "omegaconf",
        "scipy",
        "scikit-learn",
        "nltk",
        "pandas",
        "pyyaml",
        "tqdm",
        "safetensors",
        "huggingface_hub",
        "sentence-transformers",
        "iopath",
        "timm",
        "fairscale",
        "openai",
        "opencv-python-headless",
        "matplotlib",
        "seaborn",
        "bitsandbytes",
        "torchvision",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HOME": "/cache/huggingface",
        }
    )
    .add_local_dir(
        local_path=str(EASYEDIT_DIR),
        remote_path="/workspace/PME/EasyEdit",
        ignore=[
            ".git",
            "__pycache__",
            "*.pyc",
            "*.pt",
            "edited_states_*",
            "data/stats",
            "logs",
        ],
    )
    .add_local_dir(
        local_path=str(CODEPII_DATA_DIR),
        remote_path="/workspace/PME/codepii_data",
    )
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=3 * 3600,  # Hard 3-hour cap: stops automatically, never runs overnight
    retries=0,  # Fail-fast: never auto-retry on error to avoid burning credits
    volumes={
        "/cache": cache_vol,
        "/outputs": out_vol,
    },
)
def run_pme_job(
    model: str = "small",
    split: str = "edit",
    batch_size: int = 8,
    limit: int = 0,
    locality_limit: int = 0,
):
    import faulthandler
    import json

    faulthandler.enable()
    os.chdir("/workspace/PME/EasyEdit")

    # Persist mom2 stats in /cache/stats across runs
    Path("/cache/stats").mkdir(parents=True, exist_ok=True)
    Path("/cache/huggingface").mkdir(parents=True, exist_ok=True)
    data_dir = Path("/workspace/PME/EasyEdit/data")
    data_dir.mkdir(parents=True, exist_ok=True)
    stats_link = data_dir / "stats"
    if stats_link.exists() or stats_link.is_symlink():
        if stats_link.is_symlink():
            stats_link.unlink()
    if not stats_link.exists():
        stats_link.symlink_to("/cache/stats")

    cmd = [
        sys.executable,
        "-u",
        "run_memoedit_codepii.py",
        "--model",
        model,
        "--split",
        split,
        "--batch-size",
        str(batch_size),
        "--device",
        "cuda:0",
        "--output-dir",
        "/outputs",
    ]
    if limit > 0:
        cmd.extend(["--limit", str(limit)])
    if locality_limit > 0:
        cmd.extend(["--locality-limit", str(locality_limit)])

    print("Launching command:", " ".join(cmd), flush=True)
    try:
        proc = subprocess.run(cmd, check=True)
        print(f"Subprocess exited cleanly with code {proc.returncode}", flush=True)
    except Exception as exc:
        print(f"[FAIL-FAST] Job failed immediately: {exc}", flush=True)
        cache_vol.commit()
        out_vol.commit()
        raise

    cache_vol.commit()
    out_vol.commit()

    data_key = "codeparrot_small" if model == "small" else "codeparrot_1_5b"
    summary_path = Path(f"/outputs/eval_summary_{data_key}_{split}_bs{batch_size}.json")
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    return {"status": "completed_no_summary"}


@app.local_entrypoint()
def main(
    model: str = "small",
    split: str = "edit",
    batch_size: int = 8,
    limit: int = 0,
    locality_limit: int = 0,
    spawn: bool = False,
):
    import json

    if spawn:
        fn = modal.Function.from_name(APP_NAME, "run_pme_job")
        call = fn.spawn(
            model=model,
            split=split,
            batch_size=batch_size,
            limit=limit,
            locality_limit=locality_limit,
        )
        print(f"Spawned detached Modal job: function_call_id={call.object_id}")
        return

    summary = run_pme_job.remote(
        model=model,
        split=split,
        batch_size=batch_size,
        limit=limit,
        locality_limit=locality_limit,
    )
    print("=== REMOTE EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
