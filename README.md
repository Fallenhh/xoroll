# Xoroll: Precision-Matched XOR Delta Synchronization for Cross-WAN Disaggregated Post-Training

- **Research Proposal:** [https://aa.hh.sb/xoroll](https://aa.hh.sb/xoroll)
- **Presentation Slides (11 Slides):** [https://aa.hh.sb/xoroll-slides](https://aa.hh.sb/xoroll-slides)

Research project exploring precision-matched **Sparse Abelian XOR Delta** weight synchronization for Disaggregated LLM Post-Training / RL (GRPO / PPO / DAPO) where a centralized high-bandwidth Trainer cluster feeds geo-distributed, heterogeneous FP8/INT4/NVFP4 Rollout fleets (vLLM / SGLang) over the public Internet.

## Core Design

1. **Precision-Matched Sparse XOR Deltas ($12\times$–$179\times$ Over PULSE BF16):** Diffs the rollout engine's native quantized state $(\mathbf{Q}^{(t)}, \mathbf{s}^{(t)})$ using bitwise XOR deltas, cutting 671B MoE retail AWS egress from **\$177/hr (PULSE BF16) to \$1–\$15/hr**.
2. **Zero-Base-State Multi-Step Coalescing & Lock-Free `atomicXor`:** Because XOR forms an Abelian group with self-inverses ($m \oplus m = 0$), Tier-1 WAN relays coalesce arbitrary $k$-step catch-ups without storing a 671 GB base snapshot, while Rollout GPUs patch packed Marlin/NVFP4 words lock-free via `atomicXor`.
3. **Offline 4-Gate Kill Gate (`Qwen4-35B-A3B`):** Validates true wire bytes (including unquantized BF16 & row-sparse PLE/Engram layers), $k$-step XOR coalescing, and precision-induced policy lag on `Qwen/Qwen4-35B-A3B` before full systems engineering.

## Structure

```text
xoroll/
├── README.md
├── sim/
│   └── scale_delta_bench.py         # Pure-Python wire-volume, coalescing & egress-TCO simulator (35B / 70B / 671B)
└── experiments/
    └── kill_gate_rl_delta.py        # Pre-engineering 4-Gate Kill Gate script targeting Qwen/Qwen4-35B-A3B GRPO
```

## Quickstart

```bash
python3 sim/scale_delta_bench.py
python3 experiments/kill_gate_rl_delta.py --model Qwen/Qwen4-35B-A3B --steps 100 --lr 3e-6
```
