#!/usr/bin/env python3
"""
Xoroll Pre-Engineering 4-Gate Kill Gate Script (PyTorch + HuggingFace).

Measures real quantization-boundary sparsity, scale churn, and forward KL divergence
on Qwen4-35B-A3B (and other HuggingFace MoE/dense models):
  - Compares step-t dynamic FP16 scale strictly against step-(t-1) dynamic FP16 scale
  - Snaps locked scales to exact wire storage type (`float16` / `float32`) with symmetric +-2% hysteresis
  - Supports both 2D linear weights and 3D fused MoE expert tensors while separating unquantized BF16 layers
  - Simulates diverse zero-mean GRPO advantage batches and logs Master-vs-INT4 forward token KL
  - Tracks BF16, FP8-128, dynamic INT4-128, and scale-locked INT4-128 flip rates

Usage (on a multi-GPU machine with torch + transformers supporting Qwen4):
  python3 experiments/kill_gate_rl_delta.py --model Qwen/Qwen4-35B-A3B --steps 100 --lr 3e-6
"""

from __future__ import annotations

import argparse
from typing import Dict


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Xoroll 4-Gate Kill Gate (G1-G4) for Qwen4-35B-A3B")
    p.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--hysteresis", type=float, default=0.02)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--device-map", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="float32", choices=["float32", "bfloat16"])
    return p.parse_args()


def quant_int4(w, s_fp16, qmax: int = 7):
    import torch
    s = s_fp16.to(torch.float32)
    return torch.clamp(torch.round(w / s), -qmax, qmax).to(torch.int8)


def quant_fp8(w, s_fp32):
    import torch
    return torch.clamp(w / s_fp32, -448.0, 448.0).to(torch.float8_e4m3fn)


def compute_kl(logits_ref, logits_q) -> float:
    import torch
    import torch.nn.functional as F
    p_log = F.log_softmax(logits_ref.float(), dim=-1)
    q_log = F.log_softmax(logits_q.float(), dim=-1)
    kl = (p_log.exp() * (p_log - q_log)).sum(dim=-1).mean()
    return float(kl.item())


def run_kill_gate(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    print(f"[Kill Gate V2] Loading {args.model} (device_map={args.device_map}, dtype={args.dtype})...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, device_map=args.device_map, trust_remote_code=True
    )
    model.train()
    input_device = next(model.parameters()).device

    # Diverse prompt pool with alternating +1 / -1 advantage weights (simulating zero-mean GRPO)
    prompts = [
        "Solve step by step: What is the sum of all prime numbers between 10 and 30?",
        "Prove that the square root of 2 is irrational.",
        "Find all integer solutions to x^2 - y^2 = 15.",
        "Compute the derivative of f(x) = x^3 * ln(x) + sin(2x).",
        "How many ways can 5 distinct books be arranged on a shelf if 2 must stay together?",
        "Evaluate the definite integral of 3x^2 - 2x + 1 from 0 to 4.",
        "A bag contains 4 red and 6 blue balls. What is the probability of drawing 2 red balls?",
        "Simplify (2 + 3i) / (1 - i) into standard form a + bi.",
    ]
    eval_batch = tok(prompts[:4], return_tensors="pt", padding=True).to(input_device)

    g = args.group_size
    unquant_keywords = ("embed", "engram", "ple", "lm_head", "norm", "router", "conv")

    def is_unquant(name: str) -> bool:
        low = name.lower()
        # Exclude MoE routers (e.g. mlp.gate.weight) while keeping MLP gate_proj / gate_up_proj
        return any(k in low for k in unquant_keywords) or low.endswith(".gate.weight")

    # Include both 2D linear weights and 3D fused MoE expert tensors [num_experts, out, in]
    linear_params = [
        (n, p) for n, p in model.named_parameters()
        if p.ndim in (2, 3) and p.numel() % g == 0 and not is_unquant(n)
    ]
    linear_names = {n for n, _ in linear_params}
    unquant_params = [
        (n, p) for n, p in model.named_parameters()
        if n not in linear_names
    ]
    print(
        f"[Kill Gate V2] Quantized tensors: {len(linear_params)} "
        f"({sum(p.numel() for _, p in linear_params)/1e9:.2f}B params) | "
        f"Unquantized BF16 tensors: {len(unquant_params)} "
        f"({sum(p.numel() for _, p in unquant_params)/1e9:.2f}B params)"
    )

    prev_bf: Dict[str, torch.Tensor] = {}
    prev_unquant_bf: Dict[str, torch.Tensor] = {}
    prev_i4_dyn_q: Dict[str, torch.Tensor] = {}
    prev_i4_dyn_s: Dict[str, torch.Tensor] = {}
    prev_i4_lck_q: Dict[str, torch.Tensor] = {}
    locked_i4_s: Dict[str, torch.Tensor] = {}
    prev_fp8_dyn_q: Dict[str, torch.Tensor] = {}
    prev_fp8_dyn_s: Dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for name, p in unquant_params:
            prev_unquant_bf[name] = p.data.to(torch.bfloat16)
        for name, p in linear_params:
            flat = p.data.float().view(-1, g)
            amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
            s_i4 = (amax / 7.0).to(torch.float16)
            s_fp8 = (amax / 448.0).to(torch.float32)

            prev_bf[name] = p.data.to(torch.bfloat16)
            prev_i4_dyn_s[name] = s_i4.clone()
            prev_i4_dyn_q[name] = quant_int4(flat, s_i4)
            locked_i4_s[name] = s_i4.clone()
            prev_i4_lck_q[name] = prev_i4_dyn_q[name].clone()
            prev_fp8_dyn_s[name] = s_fp8.clone()
            prev_fp8_dyn_q[name] = quant_fp8(flat, s_fp8)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        # Rotate prompts + zero-mean GRPO advantage sign (+1 / -1)
        batch_texts = [prompts[(step + k) % len(prompts)] for k in range(2)]
        batch = tok(batch_texts, return_tensors="pt", padding=True).to(input_device)
        out = model(**batch, labels=batch["input_ids"])
        adv_sign = 1.0 if (step % 2 == 1) else -0.85
        (adv_sign * out.loss).backward()
        opt.step()

        tot_p = tot_g = tot_u = 0
        bf_f = u_bf_f = fp8_f = i4d_f = i4d_s = i4l_f = i4l_s = 0

        with torch.no_grad():
            for name, p in unquant_params:
                tot_u += p.numel()
                cur_u = p.data.to(torch.bfloat16)
                u_bf_f += (cur_u != prev_unquant_bf[name]).sum().item()
                prev_unquant_bf[name] = cur_u

            for name, p in linear_params:
                tot_p += p.numel()
                flat = p.data.float().view(-1, g)
                tot_g += flat.shape[0]

                cur_bf = p.data.to(torch.bfloat16)
                bf_f += (cur_bf != prev_bf[name]).sum().item()
                prev_bf[name] = cur_bf

                amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
                # Honest dynamic FP16 scale compared against step t-1 dynamic FP16 scale!
                cur_s4 = (amax / 7.0).to(torch.float16)
                i4d_s += (cur_s4 != prev_i4_dyn_s[name]).sum().item()
                cur_q4d = quant_int4(flat, cur_s4)
                i4d_f += (cur_q4d != prev_i4_dyn_q[name]).sum().item()
                prev_i4_dyn_s[name] = cur_s4
                prev_i4_dyn_q[name] = cur_q4d

                # Symmetric +-hysteresis locked FP16 scale (snapped to FP16!)
                sl = locked_i4_s[name]
                rel = (cur_s4.float() - sl.float()).abs() / sl.float().clamp(min=1e-7)
                rescale = rel > args.hysteresis
                i4l_s += rescale.sum().item()
                new_sl = torch.where(rescale, (cur_s4.float() * 1.01).to(torch.float16), sl)
                locked_i4_s[name] = new_sl
                cur_q4l = quant_int4(flat, new_sl)
                i4l_f += (cur_q4l != prev_i4_lck_q[name]).sum().item()
                prev_i4_lck_q[name] = cur_q4l

                # Honest dynamic FP8
                cur_s8 = (amax / 448.0).to(torch.float32)
                cur_q8 = quant_fp8(flat, cur_s8)
                fp8_f += (cur_q8.view(torch.uint8) != prev_fp8_dyn_q[name].view(torch.uint8)).sum().item()
                prev_fp8_dyn_s[name] = cur_s8
                prev_fp8_dyn_q[name] = cur_q8

        if step in (1, 10, 25, 50, args.steps):
            # Measure exact forward token KL between FP32 master & Scale-Locked INT4 rollout
            with torch.no_grad():
                logits_ref = model(**eval_batch).logits
                saved = {}
                for name, p in linear_params:
                    saved[name] = p.data.clone()
                    q = (prev_i4_lck_q[name].float() * locked_i4_s[name].float()).to(p.dtype)
                    p.data.copy_(q.view_as(p.data))
                logits_i4 = model(**eval_batch).logits
                kl_i4 = compute_kl(logits_ref, logits_i4)
                for name, p in linear_params:
                    p.data.copy_(saved[name])

            print(
                f"Step {step:3d} | BF16={bf_f/max(tot_p,1)*100:.3f}% | Unquant-BF16={u_bf_f/max(tot_u,1)*100:.3f}% | "
                f"FP8={fp8_f/max(tot_p,1)*100:.4f}% | "
                f"INT4-dyn={i4d_f/max(tot_p,1)*100:.4f}% (FP16 scale={i4d_s/max(tot_g,1)*100:.2f}%) | "
                f"INT4-lock={i4l_f/max(tot_p,1)*100:.4f}% (rescale={i4l_s/max(tot_g,1)*100:.3f}%) | "
                f"KL(Master||INT4-lock)={kl_i4:.5f} nats"
            )


if __name__ == "__main__":
    run_kill_gate(parse_args())
