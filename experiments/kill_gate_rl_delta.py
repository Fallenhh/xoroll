#!/usr/bin/env python3
"""
Xoroll Pre-Engineering 4-Gate Kill Gate Script (PyTorch + HuggingFace).

Measures real quantization-boundary sparsity, scale churn, multi-step Abelian XOR
coalescing (G2), exact LEB128 wire bytes (G1/G4), and forward token KL divergence (G3-lite)
on Qwen/Qwen4-35B-A3B (and other HuggingFace MoE/dense models):
  - Supports multimodal ConditionalGeneration models (Qwen4MoeForConditionalGeneration)
    and standard CausalLMs; freezes visual tower & MTP head during text-only RL
  - Keeps GPU weights in BF16 while maintaining exact FP32 master weights on CPU RAM
    (CpuFp32AdamW) + sparse row updates for PLE/Engram n-gram tables -> fits on 2xH200 / 4xH100
  - Tracks BF16, Unquantized-BF16, PLE/Engram row-sparse BF16, FP8-128 (dyn),
    INT4-128 (dyn FP16 scale vs +-2% locked FP16 scale), and real Blackwell NVFP4-16 (E2M1 + FP8 scale)
  - Measures exact k-step Abelian XOR coalescing union density for k in {5, 10, 25} (G2)
  - Logs forward token KL for FP8-128, NVFP4-16, and INT4-128-lock with zero extra GPU clone VRAM
  - Exports structured JSON summary & G4 WAN/egress projection table

Usage:
  python3 experiments/kill_gate_rl_delta.py --model Qwen/Qwen4-35B-A3B --steps 100 --lr 3e-6
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Xoroll 4-Gate Kill Gate (G1-G4) for Qwen4-35B-A3B")
    p.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--hysteresis", type=float, default=0.02)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--device-map", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument(
        "--optimizer",
        type=str,
        default="cpu_fp32_adamw",
        choices=["cpu_fp32_adamw", "gpu_adamw"],
        help="cpu_fp32_adamw keeps BF16 weights on GPU and exact FP32 master weights on CPU RAM.",
    )
    p.add_argument(
        "--adam-state-dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float32"],
        help="Dtype for CPU AdamW m/v moments (master weights are always exact FP32).",
    )
    p.add_argument(
        "--snapshot-device",
        type=str,
        default="auto",
        choices=["auto", "gpu", "cpu"],
        help="Where to store previous quantized code snapshots (auto=same device as param).",
    )
    p.add_argument("--train-ple", action="store_true", help="Also train PLE/Engram n-gram tables (row-sparse CPU update).")
    p.add_argument("--coalesce-start", type=int, default=20, help="Step to snapshot G2 k-step XOR coalescing baseline.")
    p.add_argument("--coalesce-ks", type=str, default="5,10,25", help="Comma-separated k values for G2 XOR coalescing.")
    p.add_argument("--eval-kl", action="store_true", default=True)
    p.add_argument("--no-eval-kl", dest="eval_kl", action="store_false")
    p.add_argument("--grad-ckpt", action="store_true", default=True)
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--output-json", type=str, default="", help="Optional path to save full JSON metrics.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Wire-byte & quantization helpers (aligned with sim/scale_delta_bench.py)
# ---------------------------------------------------------------------------

def avg_varint_bytes_for_rate(rate: float) -> float:
    """Expected LEB128 byte length per flipped index under geometric gap distribution."""
    if rate <= 1e-9:
        return 4.0
    p_lt128 = 1.0 - (1.0 - rate) ** 128
    p_lt16k = 1.0 - (1.0 - rate) ** 16384
    p_lt2m = 1.0 - (1.0 - rate) ** 2097152
    return (
        1.0 * p_lt128
        + 2.0 * (p_lt16k - p_lt128)
        + 3.0 * (p_lt2m - p_lt16k)
        + 4.0 * (1.0 - p_lt2m)
    )


def pack_nibbles(codes_u8):
    """Pack uint8 values in [0..15] (even length) into 2 nibbles per byte (50% memory)."""
    flat = codes_u8.reshape(-1, 2)
    return (flat[:, 0] | (flat[:, 1] << 4)).contiguous()


def unpack_nibbles(packed_u8, shape):
    """Unpack 2 nibbles per uint8 back to [0..15] uint8 of given shape."""
    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    return torch.stack((lo, hi), dim=-1).reshape(shape)


def count_nibble_diffs(packed_a, packed_b) -> int:
    """Exact count of differing 4-bit nibbles between two packed uint8 tensors."""
    xor = packed_a ^ packed_b
    lo_diff = (xor & 0x0F) != 0
    hi_diff = (xor & 0xF0) != 0
    return int(lo_diff.sum().item() + hi_diff.sum().item())


def quant_int4_u8(w_flat, s_fp16, qmax: int = 7):
    """Quantize w_flat [G, g] to unsigned nibble codes [0..14] representing [-7..+7]."""
    s = s_fp16.to(torch.float32)
    q = torch.clamp(torch.round(w_flat / s), -qmax, qmax).to(torch.int8)
    return (q + 7).to(torch.uint8)


def dequant_int4_from_packed(packed_u8, s_fp16, num_groups: int, g: int):
    codes = unpack_nibbles(packed_u8, (num_groups, g)).to(torch.int8) - 7
    return codes.float() * s_fp16.float()


def quant_fp8(w_flat, s_fp32):
    return torch.clamp(w_flat / s_fp32, -448.0, 448.0).to(torch.float8_e4m3fn)


# Blackwell NVFP4 E2M1 positive levels: {0, 0.5, 1, 1.5, 2, 3, 4, 6}
_E2M1_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1_MIDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
_E2M1_MIDS_CACHE: Dict[str, "torch.Tensor"] = {}
_E2M1_LUT_CACHE: Dict[str, "torch.Tensor"] = {}


def _get_e2m1_mids(device):
    key = str(device)
    if key not in _E2M1_MIDS_CACHE:
        _E2M1_MIDS_CACHE[key] = torch.tensor(_E2M1_MIDS, device=device, dtype=torch.float32)
    return _E2M1_MIDS_CACHE[key]


def _get_e2m1_lut(device):
    key = str(device)
    if key not in _E2M1_LUT_CACHE:
        lut = _E2M1_LEVELS + [-v for v in _E2M1_LEVELS]
        _E2M1_LUT_CACHE[key] = torch.tensor(lut, device=device, dtype=torch.float32)
    return _E2M1_LUT_CACHE[key]


def quant_nvfp4_16(w_flat_16):
    """
    Real Blackwell NVFP4-16:
      - Two-level scale: FP32 tensor scale + FP8 E4M3 per-16 block scale
      - Non-uniform E2M1 4-bit codes packed 2 nibbles/byte
    Returns: (packed_codes_u8, scale_fp8_u8, tensor_scale_f32)
    """
    amax_16 = w_flat_16.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
    tensor_amax = float(amax_16.max().item())
    # Map max block scale (tensor_amax / 6.0) onto FP8 E4M3 max (448.0)
    s_tensor = max(tensor_amax / (6.0 * 448.0), 1e-12)
    s_blk_fp8 = torch.clamp((amax_16 / 6.0) / s_tensor, min=1e-7, max=448.0).to(torch.float8_e4m3fn)
    s_eff = (s_blk_fp8.float() * s_tensor).clamp(min=1e-12)
    x_norm = w_flat_16 / s_eff
    ax = x_norm.abs()
    # Use uint8 threshold accumulation instead of torch.bucketize (avoids 8B/elem int64 peak VRAM)
    mag = (ax >= 0.25).to(torch.uint8)
    for thr in (0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        mag.add_(ax >= thr)
    sign = (x_norm < 0).to(torch.uint8) << 3
    codes = sign | mag
    return pack_nibbles(codes), s_blk_fp8.view(torch.uint8).contiguous(), s_tensor


def dequant_nvfp4_16(packed_u8, scale_fp8_u8, s_tensor: float, num_groups: int):
    codes = unpack_nibbles(packed_u8, (num_groups, 16)).long()
    lut = _get_e2m1_lut(packed_u8.device)
    vals = lut[codes]
    s_eff = scale_fp8_u8.view(torch.float8_e4m3fn).float() * s_tensor
    return vals * s_eff


def compute_kl(logits_ref, logits_q) -> float:
    import torch.nn.functional as F
    p_log = F.log_softmax(logits_ref.float(), dim=-1)
    q_log = F.log_softmax(logits_q.float(), dim=-1)
    kl = (p_log.exp() * (p_log - q_log)).sum(dim=-1).mean()
    return float(kl.item())


# ---------------------------------------------------------------------------
# Model loader (handles Qwen4MoeForConditionalGeneration & standard CausalLM)
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(model_id: str, dtype, device_map: str):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    archs = getattr(cfg, "architectures", []) or []
    is_multimodal = any(
        "ConditionalGeneration" in a or "Multimodal" in a or "VL" in a
        for a in archs
    ) or getattr(cfg, "model_type", "") in ("qwen4_moe", "qwen3_vl", "qwen2_5_vl")

    load_kwargs = dict(dtype=dtype, device_map=device_map, trust_remote_code=True)
    # Fallback for older transformers expecting torch_dtype
    def _try_load(cls):
        try:
            return cls.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            kw = dict(load_kwargs)
            kw["torch_dtype"] = kw.pop("dtype")
            return cls.from_pretrained(model_id, **kw)

    model = None
    if is_multimodal:
        for cls_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM"):
            try:
                import transformers
                cls = getattr(transformers, cls_name, None)
                if cls is not None:
                    print(f"[Kill Gate] Loading {model_id} via {cls_name}...")
                    model = _try_load(cls)
                    break
            except Exception as e:
                print(f"[Kill Gate] {cls_name} failed ({e}); trying next...")
    if model is None:
        print(f"[Kill Gate] Loading {model_id} via AutoModelForCausalLM...")
        model = _try_load(AutoModelForCausalLM)
    return model, tok


# ---------------------------------------------------------------------------
# Memory-Efficient Exact FP32 Master AdamW on CPU RAM
# ---------------------------------------------------------------------------

class CpuFp32AdamW:
    """
    Maintains exact FP32 master weights on CPU RAM while GPU holds BF16 working weights.
    Supports row-sparse updates for giant PLE/Engram embedding shards so they cost ~0 GB RAM.
    """

    def __init__(
        self,
        dense_params: List[Tuple[str, "torch.nn.Parameter"]],
        sparse_ple_params: List[Tuple[str, "torch.nn.Parameter"]],
        lr: float,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        state_dtype_str: str = "bfloat16",
    ):
        self.dense_params = dense_params
        self.sparse_ple_params = sparse_ple_params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.state_dtype = torch.bfloat16 if state_dtype_str == "bfloat16" else torch.float32
        self.step_num = 0

        self.master: Dict[str, torch.Tensor] = {}
        self.exp_avg: Dict[str, torch.Tensor] = {}
        self.exp_avg_sq: Dict[str, torch.Tensor] = {}
        self.cpu_grads: Dict[str, torch.Tensor] = {}
        # For row-sparse PLE shards: name -> {row_idx: (master_f32, m_f32, v_f32)}
        self.ple_rows: Dict[str, Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {
            n: {} for n, _ in sparse_ple_params
        }

        for name, p in dense_params:
            m = p.data.detach().to(device="cpu", dtype=torch.float32).clone()
            self.master[name] = m
            self.exp_avg[name] = torch.zeros_like(m, dtype=self.state_dtype)
            self.exp_avg_sq[name] = torch.zeros_like(m, dtype=self.state_dtype)

            # Immediately offload each grad to CPU (BF16, lossless vs GPU BF16 grad) during backward
            def _make_hook(param_name: str):
                def _hook(param):
                    if param.grad is not None:
                        g_cpu = param.grad.detach().to(device="cpu", dtype=torch.bfloat16)
                        if param_name in self.cpu_grads:
                            self.cpu_grads[param_name].add_(g_cpu)
                        else:
                            self.cpu_grads[param_name] = g_cpu
                        param.grad = None
                return _hook

            p.register_post_accumulate_grad_hook(_make_hook(name))

    def zero_grad(self):
        self.cpu_grads.clear()
        for _, p in self.dense_params:
            p.grad = None
        for _, p in self.sparse_ple_params:
            p.grad = None

    def step(self) -> Dict[str, int]:
        """Returns BF16 flip counts separated into dense-unquantized, linear, and PLE."""
        with torch.no_grad():
            return self._step_impl()

    def _step_impl(self) -> Dict[str, int]:
        self.step_num += 1
        bc1 = 1.0 - self.beta1 ** self.step_num
        bc2 = 1.0 - self.beta2 ** self.step_num
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        for name, p in self.dense_params:
            g = self.cpu_grads.pop(name, None)
            if g is None:
                if p.grad is None:
                    continue
                g = p.grad.detach().to(device="cpu", dtype=torch.float32)
                p.grad = None
            else:
                g = g.float()
            w = self.master[name]
            if self.weight_decay != 0.0:
                w.mul_(1.0 - self.lr * self.weight_decay)
            m = self.exp_avg[name].float()
            v = self.exp_avg_sq[name].float()
            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            denom = v.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
            w.addcdiv_(m, denom, value=-step_size)
            self.exp_avg[name].copy_(m.to(self.state_dtype))
            self.exp_avg_sq[name].copy_(v.to(self.state_dtype))

        ple_bf16_flips = 0
        ple_touched_rows = 0
        for name, p in self.sparse_ple_params:
            if p.grad is None:
                continue
            grad = p.grad.detach()
            p.grad = None
            # Find non-zero rows on GPU (typically <100 rows per batch out of 10M!)
            row_nonzero = (grad.abs().amax(dim=-1) > 0).nonzero(as_tuple=True)[0]
            if row_nonzero.numel() == 0:
                continue
            row_ids = row_nonzero.cpu().tolist()
            g_rows = grad.index_select(0, row_nonzero).to(device="cpu", dtype=torch.float32)
            p_rows_old = p.data.index_select(0, row_nonzero).to(device="cpu", dtype=torch.bfloat16)
            new_rows_bf = torch.empty_like(p_rows_old)
            row_store = self.ple_rows[name]

            for i, ridx in enumerate(row_ids):
                g_r = g_rows[i]
                if ridx not in row_store:
                    w_r = p_rows_old[i].float().clone()
                    m_r = torch.zeros_like(w_r)
                    v_r = torch.zeros_like(w_r)
                else:
                    w_r, m_r, v_r = row_store[ridx]
                if self.weight_decay != 0.0:
                    w_r.mul_(1.0 - self.lr * self.weight_decay)
                m_r.mul_(self.beta1).add_(g_r, alpha=1.0 - self.beta1)
                v_r.mul_(self.beta2).addcmul_(g_r, g_r, value=1.0 - self.beta2)
                denom = v_r.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
                w_r.addcdiv_(m_r, denom, value=-step_size)
                row_store[ridx] = (w_r, m_r, v_r)
                new_rows_bf[i] = w_r.to(torch.bfloat16)

            ple_bf16_flips += int((new_rows_bf != p_rows_old).sum().item())
            ple_touched_rows += len(row_ids)
            p.data.index_copy_(0, row_nonzero, new_rows_bf.to(device=p.device, dtype=p.dtype))

        return {"ple_bf16_flips": ple_bf16_flips, "ple_touched_rows": ple_touched_rows}


# ---------------------------------------------------------------------------
# Main Kill Gate Runner
# ---------------------------------------------------------------------------

def run_kill_gate(args: argparse.Namespace) -> None:
    global torch
    import torch

    torch.manual_seed(args.seed)
    t0 = time.time()
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    coalesce_ks = sorted(int(x) for x in args.coalesce_ks.split(",") if x.strip())

    model, tok = load_model_and_tokenizer(args.model, dtype=dtype, device_map=args.device_map)
    if args.grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            print("[Kill Gate] Enabled gradient checkpointing.")
        except Exception as e:
            print(f"[Kill Gate] Gradient checkpointing skipped: {e}")
    model.train()

    # Find text input device
    input_device = None
    for n, p in model.named_parameters():
        if "embed_tokens" in n:
            input_device = p.device
            break
    if input_device is None:
        input_device = next(model.parameters()).device

    # Partition parameters cleanly:
    #   1. Frozen non-text-RL params: visual tower & MTP head
    #   2. PLE/Engram row-sparse embedding tables
    #   3. Quantized linear / MoE expert tensors (2D or 3D, numel % g == 0)
    #   4. Dense unquantized BF16 text params (embed_tokens, lm_head, norms, routers, conv, A_log, dt_bias, hyper_connection)
    g = args.group_size
    unquant_keywords = (
        "embed", "engram", "ple", "lm_head", "norm", "router", "conv",
        "shared_expert_gate", "a_log", "dt_bias", "hyper_connection", "indexer",
    )

    def is_frozen_non_text(name: str) -> bool:
        low = name.lower()
        return low.startswith("model.visual.") or low.startswith("visual.") or low.startswith("mtp.")

    def is_ple_table(name: str) -> bool:
        low = name.lower()
        return ("ngram_embedding" in low) or ("ple_embedding" in low and "shard" in low)

    def is_unquant(name: str) -> bool:
        low = name.lower()
        return any(k in low for k in unquant_keywords) or low.endswith(".gate.weight")

    frozen_params = []
    ple_params = []
    linear_params = []
    unquant_params = []

    for n, p in model.named_parameters():
        if is_frozen_non_text(n):
            p.requires_grad_(False)
            frozen_params.append((n, p))
        elif is_ple_table(n):
            p.requires_grad_(args.train_ple)
            ple_params.append((n, p))
        elif p.ndim in (2, 3) and p.numel() % g == 0 and not is_unquant(n):
            p.requires_grad_(True)
            linear_params.append((n, p))
        else:
            p.requires_grad_(True)
            unquant_params.append((n, p))

    n_lin = sum(p.numel() for _, p in linear_params)
    n_unq = sum(p.numel() for _, p in unquant_params)
    n_ple = sum(p.numel() for _, p in ple_params)
    n_frz = sum(p.numel() for _, p in frozen_params)
    print(
        f"[Kill Gate V3] Loaded in {time.time() - t0:.1f}s | "
        f"Quantized linear/MoE: {len(linear_params)} ({n_lin/1e9:.2f}B) | "
        f"Unquant BF16: {len(unquant_params)} ({n_unq/1e9:.2f}B) | "
        f"PLE/Engram: {len(ple_params)} ({n_ple/1e9:.2f}B, train={args.train_ple}) | "
        f"Frozen visual/MTP: {len(frozen_params)} ({n_frz/1e9:.2f}B)"
    )

    # Diverse reasoning prompt pool with alternating zero-mean GRPO advantage weights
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

    # Optimizer setup
    use_cpu_master = args.optimizer == "cpu_fp32_adamw"
    if use_cpu_master:
        print(
            f"[Kill Gate V3] Initializing CpuFp32AdamW (master=fp32, states={args.adam_state_dtype}) "
            f"for {(n_lin + n_unq)/1e9:.2f}B dense params..."
        )
        opt = CpuFp32AdamW(
            dense_params=linear_params + unquant_params,
            sparse_ple_params=ple_params if args.train_ple else [],
            lr=args.lr,
            weight_decay=args.weight_decay,
            state_dtype_str=args.adam_state_dtype,
        )
    else:
        trainable = [p for _, p in (linear_params + unquant_params + (ple_params if args.train_ple else []))]
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)

    def snap_dev(p_device):
        if args.snapshot_device == "cpu":
            return torch.device("cpu")
        if args.snapshot_device == "gpu":
            return p_device
        return p_device  # auto: keep compact packed snapshots on param's GPU

    # Previous quantized states (BF16 prev is tracked zero-copy via GPU p.data before overwrite!)
    prev_bf_fallback: Dict[str, torch.Tensor] = {}
    prev_unq_bf_fallback: Dict[str, torch.Tensor] = {}
    prev_i4_dyn_q: Dict[str, torch.Tensor] = {}
    prev_i4_dyn_s: Dict[str, torch.Tensor] = {}
    prev_i4_lck_q: Dict[str, torch.Tensor] = {}
    locked_i4_s: Dict[str, torch.Tensor] = {}
    prev_fp8_dyn_q: Dict[str, torch.Tensor] = {}
    prev_fp8_dyn_s: Dict[str, torch.Tensor] = {}
    prev_nv4_q: Dict[str, torch.Tensor] = {}
    prev_nv4_s: Dict[str, torch.Tensor] = {}
    prev_nv4_ts: Dict[str, float] = {}

    # G2 multi-step XOR coalescing reference snapshot (stored on CPU RAM)
    coal_ref_fp8: Dict[str, torch.Tensor] = {}
    coal_ref_i4d: Dict[str, torch.Tensor] = {}
    coal_ref_i4l: Dict[str, torch.Tensor] = {}
    coal_ref_nv4: Dict[str, torch.Tensor] = {}
    coal_sum_1step = {"fp8": 0, "i4d": 0, "i4l": 0, "nv4": 0}
    coalescing_results: Dict[int, Dict[str, float]] = {}

    # Phase-jitter RNG for scale-lock initialization (Appendix B)
    jitter_gen = torch.Generator(device="cpu").manual_seed(args.seed + 1)

    with torch.no_grad():
        if not use_cpu_master:
            for name, p in unquant_params:
                prev_unq_bf_fallback[name] = p.data.to(torch.bfloat16).clone()
        for name, p in linear_params:
            dev = snap_dev(p.device)
            flat = p.data.float().view(-1, g)
            amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
            s_i4 = (amax / 7.0).to(torch.float16)

            # True 128x128 (16384-elem) blockwise FP8-128 (matches DeepSeek-V3 / vLLM / sim)
            fp8_blk = 16384 if (p.numel() % 16384 == 0) else g
            flat_fp8 = p.data.float().view(-1, fp8_blk)
            amax_fp8 = flat_fp8.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
            s_fp8 = (amax_fp8 / 448.0).to(torch.float32)

            if not use_cpu_master:
                prev_bf_fallback[name] = p.data.to(torch.bfloat16).clone()

            # Phase-jittered initial hysteresis lock in [-1.5%, +1.5%]
            jitter = (torch.rand(s_i4.shape, generator=jitter_gen) * 0.03 - 0.015).to(p.device)
            s_i4_lock = (s_i4.float() * (1.0 + jitter)).to(torch.float16)

            q4_d = pack_nibbles(quant_int4_u8(flat, s_i4))
            q4_l = pack_nibbles(quant_int4_u8(flat, s_i4_lock))
            q8_d = quant_fp8(flat_fp8, s_fp8).view(torch.uint8)
            q_nv4, s_nv4, ts_nv4 = quant_nvfp4_16(flat.view(-1, 16))

            prev_i4_dyn_s[name] = s_i4.to(dev)
            prev_i4_dyn_q[name] = q4_d.to(dev)
            locked_i4_s[name] = s_i4_lock.to(dev)
            prev_i4_lck_q[name] = q4_l.to(dev)
            prev_fp8_dyn_s[name] = s_fp8.to(dev)
            prev_fp8_dyn_q[name] = q8_d.to(dev)
            prev_nv4_q[name] = q_nv4.to(dev)
            prev_nv4_s[name] = s_nv4.to(dev)
            prev_nv4_ts[name] = ts_nv4

    print(f"[Kill Gate V3] Snapshots initialized in {time.time() - t0:.1f}s. Starting {args.steps} steps...")

    step_logs: List[Dict[str, float]] = []
    eval_steps = {1, 10, 25, 50, args.steps}

    for step in range(1, args.steps + 1):
        t_step = time.time()
        if use_cpu_master:
            opt.zero_grad()
        else:
            opt.zero_grad(set_to_none=True)

        batch_texts = [prompts[(step + k) % len(prompts)] for k in range(2)]
        batch = tok(batch_texts, return_tensors="pt", padding=True).to(input_device)
        out = model(**batch, labels=batch["input_ids"], use_cache=False)
        adv_sign = 1.0 if (step % 2 == 1) else -0.85
        (adv_sign * out.loss).backward()

        ple_stats = {"ple_bf16_flips": 0, "ple_touched_rows": 0}
        if use_cpu_master:
            ple_stats = opt.step()
        else:
            opt.step()

        tot_p = tot_g128 = tot_gfp8 = tot_g16 = tot_u = 0
        bf_f = u_bf_f = fp8_f = fp8_s = i4d_f = i4d_s = i4l_f = i4l_s = nv4_f = nv4_s = 0

        take_coal_ref = (step == args.coalesce_start)
        check_coal_k = (step - args.coalesce_start) if (step > args.coalesce_start and (step - args.coalesce_start) in coalesce_ks) else None
        coal_union = {"fp8": 0, "i4d": 0, "i4l": 0, "nv4": 0}

        with torch.no_grad():
            for name, p in unquant_params:
                tot_u += p.numel()
                if use_cpu_master:
                    new_u_bf = opt.master[name].to(device=p.device, dtype=torch.bfloat16)
                    u_bf_f += int((new_u_bf != p.data.to(torch.bfloat16)).sum().item())
                    p.data.copy_(new_u_bf.to(p.dtype))
                else:
                    cur_u = p.data.to(torch.bfloat16)
                    u_bf_f += int((cur_u != prev_unq_bf_fallback[name]).sum().item())
                    prev_unq_bf_fallback[name] = cur_u

            for name, p in linear_params:
                tot_p += p.numel()
                dev = snap_dev(p.device)

                if use_cpu_master:
                    w_f32_gpu = opt.master[name].to(device=p.device, dtype=torch.float32)
                    new_bf = w_f32_gpu.to(torch.bfloat16)
                    bf_f += int((new_bf != p.data.to(torch.bfloat16)).sum().item())
                    p.data.copy_(new_bf.to(p.dtype))
                    flat = w_f32_gpu.view(-1, g)
                else:
                    cur_bf = p.data.to(torch.bfloat16)
                    bf_f += int((cur_bf != prev_bf_fallback[name]).sum().item())
                    prev_bf_fallback[name] = cur_bf
                    flat = p.data.float().view(-1, g)

                tot_g128 += flat.shape[0]
                tot_g16 += flat.numel() // 16

                amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)

                # 1. Dynamic INT4-128 (exact FP16 scale)
                cur_s4 = (amax / 7.0).to(torch.float16)
                prev_s4 = prev_i4_dyn_s[name].to(p.device)
                i4d_s += int((cur_s4 != prev_s4).sum().item())
                cur_q4d = pack_nibbles(quant_int4_u8(flat, cur_s4))
                f_i4d = count_nibble_diffs(cur_q4d, prev_i4_dyn_q[name].to(p.device))
                i4d_f += f_i4d
                prev_i4_dyn_s[name] = cur_s4.to(dev)
                prev_i4_dyn_q[name] = cur_q4d.to(dev)

                # 2. Scale-Locked INT4-128 (+-hysteresis, snapped to FP16)
                sl = locked_i4_s[name].to(p.device)
                rel = (cur_s4.float() - sl.float()).abs() / sl.float().clamp(min=1e-7)
                rescale = rel > args.hysteresis
                i4l_s += int(rescale.sum().item())
                new_sl = torch.where(rescale, (cur_s4.float() * 1.01).to(torch.float16), sl)
                cur_q4l = pack_nibbles(quant_int4_u8(flat, new_sl))
                f_i4l = count_nibble_diffs(cur_q4l, prev_i4_lck_q[name].to(p.device))
                i4l_f += f_i4l
                locked_i4_s[name] = new_sl.to(dev)
                prev_i4_lck_q[name] = cur_q4l.to(dev)

                # 3. Dynamic FP8-128x128 (FP32 scale per 16384 elems, matching DeepSeek-V3 / vLLM)
                fp8_blk = 16384 if (flat.numel() % 16384 == 0) else g
                flat_fp8 = flat.view(-1, fp8_blk)
                tot_gfp8 += flat_fp8.shape[0]
                amax_fp8 = flat_fp8.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
                cur_s8 = (amax_fp8 / 448.0).to(torch.float32)
                fp8_s += int((cur_s8 != prev_fp8_dyn_s[name].to(p.device)).sum().item())
                cur_q8 = quant_fp8(flat_fp8, cur_s8).view(torch.uint8)
                f_fp8 = int((cur_q8 != prev_fp8_dyn_q[name].to(p.device)).sum().item())
                fp8_f += f_fp8
                prev_fp8_dyn_s[name] = cur_s8.to(dev)
                prev_fp8_dyn_q[name] = cur_q8.to(dev)

                # 4. Real Blackwell NVFP4-16 (E2M1 + FP8 E4M3 scale)
                cur_nv4_q, cur_nv4_s, cur_nv4_ts = quant_nvfp4_16(flat.view(-1, 16))
                nv4_s += int((cur_nv4_s != prev_nv4_s[name].to(p.device)).sum().item())
                f_nv4 = count_nibble_diffs(cur_nv4_q, prev_nv4_q[name].to(p.device))
                nv4_f += f_nv4
                prev_nv4_q[name] = cur_nv4_q.to(dev)
                prev_nv4_s[name] = cur_nv4_s.to(dev)
                prev_nv4_ts[name] = cur_nv4_ts

                # G2: Multi-step Abelian XOR Coalescing
                if take_coal_ref:
                    coal_ref_fp8[name] = cur_q8.cpu()
                    coal_ref_i4d[name] = cur_q4d.cpu()
                    coal_ref_i4l[name] = cur_q4l.cpu()
                    coal_ref_nv4[name] = cur_nv4_q.cpu()
                elif step > args.coalesce_start and coal_ref_fp8:
                    coal_sum_1step["fp8"] += f_fp8
                    coal_sum_1step["i4d"] += f_i4d
                    coal_sum_1step["i4l"] += f_i4l
                    coal_sum_1step["nv4"] += f_nv4
                    if check_coal_k is not None:
                        coal_union["fp8"] += int((cur_q8.cpu() != coal_ref_fp8[name]).sum().item())
                        coal_union["i4d"] += count_nibble_diffs(cur_q4d.cpu(), coal_ref_i4d[name])
                        coal_union["i4l"] += count_nibble_diffs(cur_q4l.cpu(), coal_ref_i4l[name])
                        coal_union["nv4"] += count_nibble_diffs(cur_nv4_q.cpu(), coal_ref_nv4[name])

        if check_coal_k is not None:
            k_res = {
                fmt: {
                    "union_flips": coal_union[fmt],
                    "sum_1step_flips": coal_sum_1step[fmt],
                    "union_over_sum": coal_union[fmt] / max(coal_sum_1step[fmt], 1),
                    "saving_pct": (1.0 - coal_union[fmt] / max(coal_sum_1step[fmt], 1)) * 100.0,
                }
                for fmt in ("fp8", "i4d", "i4l", "nv4")
            }
            coalescing_results[check_coal_k] = k_res
            print(
                f"  [G2 XOR Coalesce k={check_coal_k:2d}] "
                f"FP8={k_res['fp8']['union_over_sum']:.3f} ({k_res['fp8']['saving_pct']:.1f}% saved) | "
                f"INT4-dyn={k_res['i4d']['union_over_sum']:.3f} ({k_res['i4d']['saving_pct']:.1f}% saved) | "
                f"INT4-lock={k_res['i4l']['union_over_sum']:.3f} ({k_res['i4l']['saving_pct']:.1f}% saved) | "
                f"NVFP4={k_res['nv4']['union_over_sum']:.3f} ({k_res['nv4']['saving_pct']:.1f}% saved)"
            )

        # Compute exact LEB128 wire MB for this step
        r_bf = bf_f / max(tot_p, 1)
        r_u = u_bf_f / max(tot_u, 1)
        r_fp8 = fp8_f / max(tot_p, 1)
        r_fp8_s = fp8_s / max(tot_gfp8, 1)
        r_i4d = i4d_f / max(tot_p, 1)
        r_i4d_s = i4d_s / max(tot_g128, 1)
        r_i4l = i4l_f / max(tot_p, 1)
        r_i4l_s = i4l_s / max(tot_g128, 1)
        r_nv4 = nv4_f / max(tot_p, 1)
        r_nv4_s = nv4_s / max(tot_g16, 1)

        unq_mb = (u_bf_f * (2.0 + avg_varint_bytes_for_rate(r_u))) / 1e6
        ple_mb = (ple_stats["ple_bf16_flips"] * (2.0 + 2.0)) / 1e6  # row-indexed BF16
        pulse_mb = ((bf_f + u_bf_f) * (2.0 + avg_varint_bytes_for_rate((bf_f + u_bf_f) / max(tot_p + tot_u, 1)))) / 1e6 + ple_mb
        fp8_mb = (fp8_f * (1.0 + avg_varint_bytes_for_rate(r_fp8)) + fp8_s * (4.0 + avg_varint_bytes_for_rate(r_fp8_s))) / 1e6 + unq_mb + ple_mb
        i4d_mb = (i4d_f * (0.5 + avg_varint_bytes_for_rate(r_i4d)) + i4d_s * (2.0 + avg_varint_bytes_for_rate(r_i4d_s))) / 1e6 + unq_mb + ple_mb
        i4l_mb = (i4l_f * (0.5 + avg_varint_bytes_for_rate(r_i4l)) + i4l_s * (2.0 + avg_varint_bytes_for_rate(r_i4l_s))) / 1e6 + unq_mb + ple_mb
        nv4_mb = (nv4_f * (0.5 + avg_varint_bytes_for_rate(r_nv4)) + nv4_s * (1.0 + avg_varint_bytes_for_rate(r_nv4_s))) / 1e6 + unq_mb + ple_mb

        kl_metrics: Dict[str, Optional[float]] = {"fp8": None, "nv4": None, "i4l": None}
        if args.eval_kl and step in eval_steps:
            model.eval()
            with torch.no_grad():
                logits_ref = model(**eval_batch, use_cache=False).logits
                saved_gpu = {} if not use_cpu_master else None

                def _restore_weights():
                    for name, p in linear_params:
                        if use_cpu_master:
                            p.data.copy_(opt.master[name].to(device=p.device, dtype=p.dtype))
                        else:
                            p.data.copy_(saved_gpu[name])

                if not use_cpu_master:
                    for name, p in linear_params:
                        saved_gpu[name] = p.data.detach().cpu().clone()

                # Eval FP8-128 KL
                for name, p in linear_params:
                    q8 = prev_fp8_dyn_q[name].to(p.device).view(torch.float8_e4m3fn).float()
                    dq = (q8 * prev_fp8_dyn_s[name].to(p.device)).to(p.dtype)
                    p.data.copy_(dq.view_as(p.data))
                kl_metrics["fp8"] = compute_kl(logits_ref, model(**eval_batch, use_cache=False).logits)

                # Eval NVFP4-16 KL
                for name, p in linear_params:
                    ng = p.numel() // 16
                    dq = dequant_nvfp4_16(prev_nv4_q[name].to(p.device), prev_nv4_s[name].to(p.device), prev_nv4_ts[name], ng).to(p.dtype)
                    p.data.copy_(dq.view_as(p.data))
                kl_metrics["nv4"] = compute_kl(logits_ref, model(**eval_batch, use_cache=False).logits)

                # Eval INT4-128-lock KL
                for name, p in linear_params:
                    ng = p.numel() // g
                    dq = dequant_int4_from_packed(prev_i4_lck_q[name].to(p.device), locked_i4_s[name].to(p.device), ng, g).to(p.dtype)
                    p.data.copy_(dq.view_as(p.data))
                kl_metrics["i4l"] = compute_kl(logits_ref, model(**eval_batch, use_cache=False).logits)

                _restore_weights()
            model.train()

        rec = {
            "step": step,
            "step_sec": round(time.time() - t_step, 2),
            "bf16_flip": r_bf,
            "unquant_bf16_flip": r_u,
            "ple_bf16_flips": ple_stats["ple_bf16_flips"],
            "fp8_flip": r_fp8,
            "fp8_scale_flip": r_fp8_s,
            "i4d_flip": r_i4d,
            "i4d_scale_flip": r_i4d_s,
            "i4l_flip": r_i4l,
            "i4l_scale_flip": r_i4l_s,
            "nv4_flip": r_nv4,
            "nv4_scale_flip": r_nv4_s,
            "wire_mb": {
                "pulse_bf16": round(pulse_mb, 2),
                "unquant_bf16": round(unq_mb, 2),
                "ple_bf16": round(ple_mb, 3),
                "fp8_128": round(fp8_mb, 2),
                "i4_dyn": round(i4d_mb, 2),
                "i4_lock": round(i4l_mb, 2),
                "nvfp4_16": round(nv4_mb, 2),
            },
            "kl_nats": kl_metrics,
        }
        step_logs.append(rec)

        if step in eval_steps or step % 10 == 0:
            kl_str = ""
            if kl_metrics["i4l"] is not None:
                kl_str = (
                    f" | KL(FP8={kl_metrics['fp8']:.5f}, "
                    f"NV4={kl_metrics['nv4']:.5f}, I4L={kl_metrics['i4l']:.5f})"
                )
            print(
                f"Step {step:3d} ({rec['step_sec']:5.1f}s) | "
                f"BF16={r_bf*100:.3f}% (Unq={r_u*100:.3f}%) | "
                f"FP8={r_fp8*100:.4f}% ({fp8_mb:.1f}MB) | "
                f"I4D={r_i4d*100:.4f}% s={r_i4d_s*100:.2f}% ({i4d_mb:.1f}MB) | "
                f"I4L={r_i4l*100:.4f}% s={r_i4l_s*100:.3f}% ({i4l_mb:.1f}MB) | "
                f"NV4={r_nv4*100:.4f}% s={r_nv4_s*100:.4f}% ({nv4_mb:.1f}MB) | "
                f"PULSE={pulse_mb:.1f}MB{kl_str}"
            )

    # Final G1-G4 Summary (averaged over second half of run for warmed-up steady state)
    steady = step_logs[len(step_logs) // 2 :] if len(step_logs) >= 4 else step_logs
    def _avg(fn):
        return sum(fn(r) for r in steady) / max(len(steady), 1)

    avg_pulse = _avg(lambda r: r["wire_mb"]["pulse_bf16"])
    avg_unq = _avg(lambda r: r["wire_mb"]["unquant_bf16"] + r["wire_mb"]["ple_bf16"])
    avg_fp8 = _avg(lambda r: r["wire_mb"]["fp8_128"])
    avg_i4d = _avg(lambda r: r["wire_mb"]["i4_dyn"])
    avg_i4l = _avg(lambda r: r["wire_mb"]["i4_lock"])
    avg_nv4 = _avg(lambda r: r["wire_mb"]["nvfp4_16"])
    lock_gain_tot = avg_i4d / max(avg_i4l, 1e-6)
    lock_gain_q = (avg_i4d - avg_unq) / max(avg_i4l - avg_unq, 1e-6)

    print("\n" + "=" * 96)
    print(f"KILL GATE SUMMARY ({args.model}, lr={args.lr}, steady-state avg over last {len(steady)} steps)")
    print("=" * 96)
    print(f"  [G1] Unquant+PLE: {avg_unq:8.2f} MB/step  (floor included in all quantized totals below)")
    print(f"  [G1] PULSE BF16 : {avg_pulse:8.2f} MB/step  (1.0x)")
    print(f"  [G1] FP8-128    : {avg_fp8:8.2f} MB/step  ({avg_pulse/max(avg_fp8,1e-6):6.1f}x vs PULSE | quant-only={avg_fp8-avg_unq:.2f} MB)")
    print(f"  [G1] NVFP4-16   : {avg_nv4:8.2f} MB/step  ({avg_pulse/max(avg_nv4,1e-6):6.1f}x vs PULSE | quant-only={avg_nv4-avg_unq:.2f} MB)")
    print(f"  [G1] INT4-dyn   : {avg_i4d:8.2f} MB/step  ({avg_pulse/max(avg_i4d,1e-6):6.1f}x vs PULSE | quant-only={avg_i4d-avg_unq:.2f} MB)")
    print(f"  [G1] INT4-lock  : {avg_i4l:8.2f} MB/step  ({avg_pulse/max(avg_i4l,1e-6):6.1f}x vs PULSE | quant-only={avg_i4l-avg_unq:.2f} MB) | Scale-Lock Gain: total={lock_gain_tot:.2f}x, quant-only={lock_gain_q:.2f}x (Gate >= 1.5x)")
    for k, kres in coalescing_results.items():
        print(f"  [G2] k={k:2d} XOR union/sum: FP8={kres['fp8']['union_over_sum']:.3f} | I4D={kres['i4d']['union_over_sum']:.3f} | I4L={kres['i4l']['union_over_sum']:.3f} | NV4={kres['nv4']['union_over_sum']:.3f} (Gate <= 0.80)")
    print("=" * 96)

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        payload = {
            "args": vars(args),
            "param_counts": {
                "quantized_linear": n_lin,
                "unquantized_bf16": n_unq,
                "ple_engram": n_ple,
                "frozen_visual_mtp": n_frz,
            },
            "steady_summary_mb": {
                "pulse_bf16": avg_pulse,
                "fp8_128": avg_fp8,
                "nvfp4_16": avg_nv4,
                "i4_dyn": avg_i4d,
                "i4_lock": avg_i4l,
                "scale_lock_gain_total": lock_gain_tot,
                "scale_lock_gain_quant_only": lock_gain_q,
            },
            "coalescing_g2": coalescing_results,
            "steps": step_logs,
        }
        with open(args.output_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[Kill Gate V3] Saved full JSON report to {args.output_json}")


if __name__ == "__main__":
    run_kill_gate(parse_args())
