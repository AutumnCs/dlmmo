#!/usr/bin/env python
"""Smoke-test flash-attn-4 before wiring it into DriveLMM-o1.

This intentionally tests FA4 directly first. If these kernels fail, model-level
FA4 cannot be trusted yet, regardless of DriveLMM wrapper changes.
"""

import argparse
import os
import traceback


def run_kernel_smoke(seq_len: int, heads: int, head_dim: int, dtype_name: str) -> bool:
    import torch
    from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func

    dtype = getattr(torch, dtype_name)
    q = torch.randn(1, seq_len, heads, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(1, seq_len, heads, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(1, seq_len, heads, head_dim, device="cuda", dtype=dtype)

    print(f"[fa4] dense: B=1 S={seq_len} H={heads} D={head_dim} dtype={dtype_name}")
    y = flash_attn_func(q, k, v, causal=True, pack_gqa=False)
    torch.cuda.synchronize()
    print(f"[fa4] dense ok: shape={tuple(y.shape)} dtype={y.dtype}")

    cu = torch.tensor([0, seq_len], device="cuda", dtype=torch.int32)
    print(f"[fa4] varlen: total={seq_len} H={heads} D={head_dim} dtype={dtype_name}")
    z = flash_attn_varlen_func(
        q.reshape(seq_len, heads, head_dim),
        k.reshape(seq_len, heads, head_dim),
        v.reshape(seq_len, heads, head_dim),
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=seq_len,
        max_seqlen_k=seq_len,
        causal=False,
        pack_gqa=False,
    )
    torch.cuda.synchronize()
    print(f"[fa4] varlen ok: shape={tuple(z.shape)} dtype={z.dtype}")
    return True


def run_model_import(model_root: str) -> bool:
    os.environ["DRIVELMMO1_USE_FA4"] = "1"

    import torch
    from models.drivelmmo1.src import InternLM2Tokenizer, InternVLChatModel

    print(f"[model] loading with FA4 enabled: {model_root}")
    model = InternVLChatModel.from_pretrained(
        model_root,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        device_map="auto",
    ).eval()
    tokenizer = InternLM2Tokenizer.from_pretrained(model_root, use_fast=False)
    print(f"[model] loaded: {type(model).__name__}, tokenizer={type(tokenizer).__name__}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dtype", choices=["float16", "bfloat16"], default="bfloat16")
    parser.add_argument("--model-root", default="./models/drivelmmo1/weights")
    parser.add_argument("--model-import", action="store_true", help="Also try loading DriveLMM-o1 with DRIVELMMO1_USE_FA4=1.")
    args = parser.parse_args()

    try:
        import flash_attn
        import torch
        print(f"[env] torch={torch.__version__} cuda={torch.version.cuda} device={torch.cuda.get_device_name(0)}")
        print(f"[env] flash_attn={getattr(flash_attn, '__version__', 'unknown')}")
        run_kernel_smoke(args.seq_len, args.heads, args.head_dim, args.dtype)
        if args.model_import:
            run_model_import(args.model_root)
    except Exception:
        print("[fail] FA4 smoke failed:")
        traceback.print_exc()
        return 1

    print("[ok] FA4 smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
