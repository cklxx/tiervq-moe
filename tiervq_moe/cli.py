"""Command-line interface for TierVQ-MoE."""

import argparse
import json
import time
import torch
import torch.nn.functional as F

from .codebook import CODEBOOK_PRESETS, build_standard_codebooks
from .hadamard import fwht_lastdim
from .quantizer import encode_matrix_vq, swiglu_vq_forward, QuantizedExpertVQ, estimate_memory_footprint_gb


def cmd_memory_plan(args: argparse.Namespace) -> None:
    plan = estimate_memory_footprint_gb(
        num_layers=args.layers,
        num_experts=args.experts,
        d_model=args.d_model,
        d_inter=args.d_inter,
        hot_k=args.hot_k,
        hot_bpw=args.hot_bpw,
        cold_bpw=args.cold_bpw,
        cold_group_size=args.group_size,
        cold_covers_all_experts=args.cold_all,
        core_gb=args.core_gb,
    )
    print(json.dumps(plan, indent=2))


def cmd_build_codebook(args: argparse.Namespace) -> None:
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    t0 = time.time()
    cbs = build_standard_codebooks(keys=keys, n_samples=args.samples, iters=args.iters, seed=args.seed, device=args.device)
    torch.save(cbs, args.out)
    print(f"Saved {len(cbs)} universal Gaussian VQ codebooks to {args.out} in {time.time() - t0:.1f}s")
    for k, v in cbs.items():
        spec = CODEBOOK_PRESETS[k]
        print(f"  - {k:8s}: shape={tuple(v.shape)}, bpw={spec.bits_per_weight:.2f}, pack={spec.pack_mode}, LUT={spec.lut_bytes_fp16/1024:.1f} KB")


def cmd_bench_swiglu(args: argparse.Namespace) -> None:
    """Demonstrate RMS Variance-Preserving Scaling (beta=1.0) vs LS (beta=0.0) on a synthetic SwiGLU expert."""
    torch.manual_seed(0)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    spec = CODEBOOK_PRESETS[args.codebook]
    cb = build_standard_codebooks(keys=[spec.key], n_samples=50_000, iters=25, seed=0, device=dev)[spec.key].to(dev)

    d_model, d_inter = args.d_model, args.d_inter
    w1 = torch.randn(d_inter, d_model, device=dev) * (1.0 / (d_model ** 0.5))
    w3 = torch.randn(d_inter, d_model, device=dev) * (1.0 / (d_model ** 0.5))
    w2 = torch.randn(d_model, d_inter, device=dev) * (1.0 / (d_inter ** 0.5))
    x = torch.randn(64, d_model, device=dev)
    y_ref = F.linear(F.silu(F.linear(x, w1)) * F.linear(x, w3), w2)
    x_rot = fwht_lastdim(x, block_size=256)

    print(f"SwiGLU {spec.key} ({spec.bits_per_weight:.2f} bpw, pack={spec.pack_mode}) on {dev} [{d_model}->{d_inter}->{d_model}]:")
    for beta in (0.0, 0.5, 1.0):
        exp = QuantizedExpertVQ(
            w1=encode_matrix_vq(w1, cb, group_size=256, pack_mode=spec.pack_mode, beta=beta),
            w2=encode_matrix_vq(w2, cb, group_size=256, pack_mode=spec.pack_mode, beta=beta),
            w3=encode_matrix_vq(w3, cb, group_size=256, pack_mode=spec.pack_mode, beta=beta),
        )
        y_q = swiglu_vq_forward(x_rot, exp, cb, swiglu_limit=10.0)
        norm_ratio = (y_q.norm() / y_ref.norm()).item()
        cos = F.cosine_similarity(y_ref.flatten(), y_q.flatten(), dim=0).item()
        rel_err = ((y_ref - y_q).norm() / y_ref.norm()).item()
        print(f"  beta={beta:.1f} | norm_ratio={norm_ratio:.3f} | cos={cos:.4f} | rel_L2={rel_err:.4f} | size={exp.nbytes/1e6:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(prog="tiervq-moe", description="TierVQ-MoE Dual-Tier Compression Toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mem = sub.add_parser("memory-plan", help="Calculate exact TierVQ-MoE memory footprint")
    p_mem.add_argument("--layers", type=int, default=40)
    p_mem.add_argument("--experts", type=int, default=384)
    p_mem.add_argument("--d-model", type=int, default=5120)
    p_mem.add_argument("--d-inter", type=int, default=2304)
    p_mem.add_argument("--hot-k", type=int, default=48)
    p_mem.add_argument("--hot-bpw", type=float, default=4.25)
    p_mem.add_argument("--cold-bpw", type=float, default=1.00)
    p_mem.add_argument("--group-size", type=int, default=256)
    p_mem.add_argument("--cold-all", action="store_true", help="Keep Cold VQ copies for all N experts (including Hot)")
    p_mem.add_argument("--core-gb", type=float, default=10.24)
    p_mem.set_defaults(func=cmd_memory_plan)

    p_cb = sub.add_parser("build-codebook", help="Train and save universal Gaussian VQ codebooks")
    p_cb.add_argument("--keys", type=str, default="8d_256,8d_1024,4d_64,8d_4096,4d_256")
    p_cb.add_argument("--samples", type=int, default=200_000)
    p_cb.add_argument("--iters", type=int, default=40)
    p_cb.add_argument("--seed", type=int, default=0)
    p_cb.add_argument("--device", type=str, default=None)
    p_cb.add_argument("--out", type=str, default="gaussian_vq_codebooks.pt")
    p_cb.set_defaults(func=cmd_build_codebook)

    p_b = sub.add_parser("bench-swiglu", help="Compare beta=0.0 (LS) vs beta=1.0 (RMS) on a SwiGLU expert")
    p_b.add_argument("--codebook", type=str, default="8d_256", choices=list(CODEBOOK_PRESETS.keys()))
    p_b.add_argument("--d-model", type=int, default=1024)
    p_b.add_argument("--d-inter", type=int, default=512)
    p_b.add_argument("--device", type=str, default=None)
    p_b.set_defaults(func=cmd_bench_swiglu)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
