"""Run any experiment script under scripts/ on a single Modal GPU container.

Local usage:
    modal run scripts/run_modal.py --script run_ten_turn.py --gpu L4 --args "--repeats 1"
    modal run scripts/run_modal.py --script run_ten_turn.py --gpu A100-40GB --args "--repeats 3"
    modal volume get who-ate-my-kv-results run_ten_turn_a100-40gb results/
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "who-ate-my-kv"
SCRIPTS_DIR = Path(__file__).resolve().parent

# defaulting to explicit A100-40GB so Modal never upgrades silently to 80 GB
DEFAULT_GPU = "A100-40GB"

app = modal.App(APP_NAME)
cache_vol = modal.Volume.from_name("who-ate-my-kv-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("who-ate-my-kv-results", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    # installing gcc so Triton and torch.compile work on slim Debian
    .apt_install("build-essential")
    .uv_pip_install("vllm==0.34.0", "httpx>=0.27")
    .add_local_dir(
        SCRIPTS_DIR, remote_path="/app/scripts", ignore=["__pycache__", "*.pyc"]
    )
)


def _write_env_manifest(out_dir: Path, gpu_spec: str) -> None:
    """Record GPU, driver, and package versions alongside the run output.

    Args:
        out_dir: Directory where env_manifest.json will be written.
        gpu_spec: Modal GPU string requested for this container.
    """
    import torch
    import transformers
    import vllm

    driver = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    manifest = {
        "gpu_spec": gpu_spec,
        "gpu_name": torch.cuda.get_device_name(0),
        "nvidia_smi": driver,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
    }
    (out_dir / "env_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[modal] Environment: {json.dumps(manifest)}")


@app.function(
    image=image,
    gpu=DEFAULT_GPU,
    timeout=3600,
    volumes={"/cache": cache_vol, "/vol": results_vol},
)
def run_script_remote(
    script: str,
    script_args: list[str],
    run_name: str,
    gpu_spec: str,
) -> str:
    """Execute a script from /app/scripts inside one GPU container over localhost.

    Args:
        script: Filename under scripts/ (e.g. run_ten_turn.py).
        script_args: Extra CLI arguments forwarded to the script.
        run_name: Subdirectory name under /vol for raw outputs.
        gpu_spec: Modal GPU string requested for this container.

    Returns:
        Volume-relative output directory path.
    """
    out_dir = Path("/vol") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_env_manifest(out_dir, gpu_spec)

    env = {
        **os.environ,
        "VLLM_BIN": shutil.which("vllm") or "vllm",
        "OUT_DIR": str(out_dir),
        "PYTHONUNBUFFERED": "1",
        # pointing caches at /cache because /root/.cache already contains uv files from image build
        "XDG_CACHE_HOME": "/cache",
        "HF_HOME": "/cache/huggingface",
        "VLLM_CACHE_ROOT": "/cache/vllm",
    }
    cmd = [sys.executable, f"/app/scripts/{script}", *script_args]
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        # committing volumes even on failure so partial logs are never lost
        results_vol.commit()
        cache_vol.commit()
    return run_name


@app.local_entrypoint()
def main(
    script: str,
    gpu: str = DEFAULT_GPU,
    args: str = "",
    run_name: str = "",
) -> None:
    """Launch a script under scripts/ on Modal and print the download command.

    Args:
        script: Script filename under scripts/ (e.g. run_ten_turn.py).
        gpu: Modal GPU spec (e.g. L4, A100-40GB, A100-80GB).
        args: Optional extra CLI flags passed through to the script.
        run_name: Optional output folder name in the results volume.
    """
    script_name = Path(script).name
    if not (SCRIPTS_DIR / script_name).is_file():
        raise FileNotFoundError(f"Script not found in {SCRIPTS_DIR}: {script_name}")
    if gpu.upper() == "A100":
        raise ValueError(
            "Pass A100-40GB or A100-80GB explicitly so Modal does not upgrade silently."
        )

    gpu_slug = gpu.lower().replace(":", "_")
    target = run_name or f"{Path(script_name).stem}_{gpu_slug}"
    saved_dir = run_script_remote.with_options(gpu=gpu).remote(
        script=script_name,
        script_args=shlex.split(args),
        run_name=target,
        gpu_spec=gpu,
    )
    print("\n[modal] Done. Pull raw results locally with:")
    print(f"  modal volume get who-ate-my-kv-results {saved_dir} results/")
