#!/usr/bin/env python3
"""
Modal runner for Xoroll 4-Gate Kill Gate (G1-G4).

Caches HuggingFace weights on a persistent Modal Volume (`xoroll-hf-cache`)
and writes structured JSON metrics to `xoroll-results` + pulls them locally.

Quickstart:
  1. modal setup                                       # one-time auth
  2. modal run experiments/modal_kill_gate.py --mode dryrun --steps 30
  3. modal run experiments/modal_kill_gate.py --mode qwen4 --steps 100 --lr 3e-6
  4. modal run experiments/modal_kill_gate.py --mode qwen4 --steps 100 --lr 1e-6
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "xoroll-kill-gate"
app = modal.App(APP_NAME)

hf_cache_vol = modal.Volume.from_name("xoroll-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("xoroll-results", create_if_missing=True)

LOCAL_SCRIPT = Path(__file__).resolve().parent / "kill_gate_rl_delta.py"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=5.0.0",
        "accelerate>=1.0.0",
        "safetensors",
        "sentencepiece",
        "huggingface_hub",
        "einops",
        "tiktoken",
        "xgrammar",
        "pillow",
    )
    .env(
        {
            "HF_HOME": "/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "OMP_NUM_THREADS": "32",
        }
    )
    .add_local_file(str(LOCAL_SCRIPT), "/root/kill_gate_rl_delta.py")
)


def _exec_kill_gate(
    model: str,
    steps: int,
    lr: float,
    optimizer: str,
    adam_state_dtype: str,
    snapshot_device: str,
    device_map: str,
    train_ple: bool,
    coalesce_start: int,
    coalesce_ks: str,
    tag: str,
) -> dict:
    import json

    out_path = f"/results/{tag}.json"
    cmd = [
        "python3",
        "-u",
        "/root/kill_gate_rl_delta.py",
        "--model",
        model,
        "--steps",
        str(steps),
        "--lr",
        str(lr),
        "--optimizer",
        optimizer,
        "--adam-state-dtype",
        adam_state_dtype,
        "--snapshot-device",
        snapshot_device,
        "--device-map",
        device_map,
        "--coalesce-start",
        str(coalesce_start),
        "--coalesce-ks",
        coalesce_ks,
        "--output-json",
        out_path,
    ]
    if train_ple:
        cmd.append("--train-ple")

    print(f"[Modal] Running: {' '.join(cmd)}", flush=True)
    try:
        subprocess.run(cmd, check=True)
    finally:
        hf_cache_vol.commit()
    results_vol.commit()

    with open(out_path, "r") as f:
        return json.load(f)


@app.function(
    image=image,
    gpu="H100",
    cpu=8,
    memory=65536,
    timeout=1800,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_dryrun(
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    steps: int = 30,
    lr: float = 3e-6,
    coalesce_start: int = 5,
    coalesce_ks: str = "5,10,25",
    tag: str = "dryrun",
) -> dict:
    return _exec_kill_gate(
        model=model,
        steps=steps,
        lr=lr,
        optimizer="cpu_fp32_adamw",
        adam_state_dtype="bfloat16",
        snapshot_device="gpu",
        device_map="auto",
        train_ple=False,
        coalesce_start=coalesce_start,
        coalesce_ks=coalesce_ks,
        tag=tag,
    )


@app.function(
    image=image,
    gpu="H200:2",
    cpu=32,
    memory=622592,  # 608 GiB host RAM for CPU FP32 master + BF16 grads + packed snapshots + G2 ref
    timeout=7200,
    volumes={"/hf_cache": hf_cache_vol, "/results": results_vol},
)
def run_qwen4(
    model: str = "Qwen/Qwen4-35B-A3B",
    steps: int = 100,
    lr: float = 3e-6,
    adam_state_dtype: str = "bfloat16",
    snapshot_device: str = "cpu",
    device_map: str = "balanced",
    train_ple: bool = False,
    coalesce_start: int = 20,
    coalesce_ks: str = "5,10,25",
    tag: str = "qwen4_35b_a3b_lr3e-6",
) -> dict:
    return _exec_kill_gate(
        model=model,
        steps=steps,
        lr=lr,
        optimizer="cpu_fp32_adamw",
        adam_state_dtype=adam_state_dtype,
        snapshot_device=snapshot_device,
        device_map=device_map,
        train_ple=train_ple,
        coalesce_start=coalesce_start,
        coalesce_ks=coalesce_ks,
        tag=tag,
    )


@app.local_entrypoint()
def main(
    mode: str = "qwen4",
    model: str = "",
    steps: int = 100,
    lr: float = 3e-6,
    train_ple: bool = False,
    coalesce_start: int = 20,
    coalesce_ks: str = "5,10,25",
    tag: str = "",
):
    import json

    if mode == "dryrun":
        m = model or "Qwen/Qwen2.5-1.5B-Instruct"
        s = steps if steps != 100 else 30
        cs = coalesce_start if coalesce_start != 20 else 5
        t = tag or f"dryrun_{m.split('/')[-1]}_lr{lr}"
        data = run_dryrun.remote(
            model=m, steps=s, lr=lr, coalesce_start=cs, coalesce_ks=coalesce_ks, tag=t
        )
    elif mode == "qwen4":
        m = model or "Qwen/Qwen4-35B-A3B"
        t = tag or f"{m.split('/')[-1]}_s{steps}_lr{lr}"
        data = run_qwen4.remote(
            model=m,
            steps=steps,
            lr=lr,
            train_ple=train_ple,
            coalesce_start=coalesce_start,
            coalesce_ks=coalesce_ks,
            tag=t,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'dryrun' or 'qwen4'.")

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    local_out = out_dir / f"{t}.json"
    local_out.write_text(json.dumps(data, indent=2))
    print(f"\n[Modal] Downloaded full JSON results to: {local_out}")
