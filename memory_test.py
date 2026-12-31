"""
文件作用：在目标 GPU 上测试 120M Dense-RDT 的最大安全 micro batch。
测试会执行 forward + backward + AdamW optimizer.step，因此 activation、gradients、
optimizer states 都会被计入显存峰值。输出 config.txt，train.py 会读取其中的
micro_batch_size、grad_accum_steps 和 gradient_checkpointing 配置。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch

from rdt_slm.config import RDTConfig
from rdt_slm.env_check import attention_sanity_check
from rdt_slm.tokenizer_utils import TokenizerAdapter
from rdt_slm.model import te_fp8_available, RDTLanguageModel, count_parameters, transformer_engine_fp8_context


def enable_tf32() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
            torch.backends.cuda.matmul.fp32_precision = "tf32"
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cudnn.conv, "fp32_precision"):
            torch.backends.cudnn.conv.fp32_precision = "tf32"
        else:
            torch.backends.cudnn.allow_tf32 = True


def build_weight_decay_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith("input_gate") or name.endswith("state_log_decay"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def build_adamw(parameters, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    has_param_groups = isinstance(parameters, list) and len(parameters) > 0 and isinstance(parameters[0], dict)
    kwargs = dict(lr=lr, betas=(0.9, 0.95), eps=1e-8)
    if not has_param_groups:
        kwargs["weight_decay"] = weight_decay
    try:
        return torch.optim.AdamW(parameters, **kwargs, fused=True)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(parameters, **kwargs)


def try_run(
    model: RDTLanguageModel,
    optimizer: torch.optim.Optimizer,
    seq_len: int,
    batch_size: int,
    recurrence_steps: int,
    dtype: torch.dtype,
    reserve_bytes: int,
    *,
    mtp_weight: float,
    logit_chunk_size: int,
) -> tuple[bool, int]:
    device = next(model.parameters()).device
    peak_reserved = 0
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mtp_offset = 3 if mtp_weight > 0.0 else 1
        x = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len + mtp_offset), device=device)
        input_ids = x[:, :seq_len].contiguous()
        labels = x[:, 1 : seq_len + 1].contiguous()
        mtp_labels = x[:, mtp_offset : mtp_offset + seq_len].contiguous() if mtp_weight > 0.0 else None
        optimizer.zero_grad(set_to_none=True)
        # Initialize Adam moments before measuring the steady-state activation peak.
        # The second microbatch overlaps existing gradients with saved activations.
        def backward():
            autocast_ctx = torch.autocast(device_type="cuda", dtype=dtype) if dtype != torch.float32 else nullcontext()
            with autocast_ctx, transformer_engine_fp8_context(model.cfg.use_fp8_linears):
                loss = model(
                    input_ids,
                    labels,
                    recurrence_steps=recurrence_steps,
                    return_logits=False,
                    mtp_labels=mtp_labels,
                    mtp_weight=mtp_weight,
                    logit_chunk_size=logit_chunk_size,
                )["loss"]
            loss.backward()

        if not optimizer.state:
            backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        backward()
        backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        peak_reserved = torch.cuda.max_memory_reserved(device)
        free, _ = torch.cuda.mem_get_info(device)
        ok = peak_reserved + reserve_bytes <= free + torch.cuda.memory_reserved(device)
        del x, input_ids, labels, mtp_labels
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return ok, int(peak_reserved)
    except torch.cuda.OutOfMemoryError:
        try:
            peak_reserved = torch.cuda.max_memory_reserved(device)
        except RuntimeError:
            peak_reserved = 0
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return False, int(peak_reserved)


def find_batch(
    model: RDTLanguageModel,
    optimizer: torch.optim.Optimizer,
    seq_len: int,
    recurrence_steps: int,
    dtype: torch.dtype,
    max_batch: int,
    reserve_bytes: int,
    *,
    mtp_weight: float,
    logit_chunk_size: int,
) -> tuple[int, int]:
    ok = 0
    ok_peak = 0
    batch = 1
    while batch <= max_batch:
        fits, peak = try_run(
            model,
            optimizer,
            seq_len,
            batch,
            recurrence_steps,
            dtype,
            reserve_bytes,
            mtp_weight=mtp_weight,
            logit_chunk_size=logit_chunk_size,
        )
        if not fits:
            break
        ok = batch
        ok_peak = peak
        batch *= 2
    lo, hi = ok + 1, min(batch - 1, max_batch)
    while lo <= hi:
        mid = (lo + hi) // 2
        fits, peak = try_run(
            model,
            optimizer,
            seq_len,
            mid,
            recurrence_steps,
            dtype,
            reserve_bytes,
            mtp_weight=mtp_weight,
            logit_chunk_size=logit_chunk_size,
        )
        if fits:
            ok = mid
            ok_peak = peak
            lo = mid + 1
        else:
            hi = mid - 1
    return ok, ok_peak


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--out", default="config.txt")
    parser.add_argument("--seq_lens", nargs="+", type=int, default=[512, 1024, 2048])
    parser.add_argument("--recurrence_steps", type=int, default=4)
    parser.add_argument("--max_batch", type=int, default=128)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--target_tokens_per_step", type=int, default=262144)
    parser.add_argument("--reserve_gb", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--mtp_weight", type=float, default=0.0)
    parser.add_argument("--logit_chunk_size", type=int, default=8192)
    parser.add_argument("--ffn_hidden_size", "--ffn_dim", "--expert_hidden_size", dest="ffn_hidden_size", type=int, default=2816)
    parser.add_argument("--use_fp8_linears", dest="use_fp8_linears", action="store_true", default=True)
    parser.add_argument("--disable_fp8_linears", dest="use_fp8_linears", action="store_false")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for memory_test.py")
    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 CUDA 设备不支持 BF16；请改用 --dtype fp16")
    if args.use_fp8_linears and not te_fp8_available():
        print("警告：当前环境不支持 Transformer Engine FP8，显存测试将关闭 FP8 Linear", flush=True)
        args.use_fp8_linears = False

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    enable_tf32()
    device = torch.device("cuda")
    cfg = RDTConfig(
        vocab_size=TokenizerAdapter(args.tokenizer).vocab_size,
        use_flash_attn=attention_sanity_check(dtype)["flash_attn2_ok"],
        max_seq_len=max(args.seq_lens),
        use_fp8_linears=args.use_fp8_linears,
        ffn_hidden_size=args.ffn_hidden_size,
        use_mtp_head=args.mtp_weight > 0.0,
    )
    model = RDTLanguageModel(cfg).to(device)
    model.set_rope_dtype(dtype)
    model.train()
    optimizer = build_adamw(build_weight_decay_param_groups(model, args.weight_decay), lr=args.lr, weight_decay=args.weight_decay)
    params = count_parameters(model)
    results = {}
    reserve_bytes = int(args.reserve_gb * 1024**3)

    for seq_len in args.seq_lens:
        gc.collect()
        torch.cuda.empty_cache()
        model.cfg.gradient_checkpointing = False
        batch, peak = find_batch(
            model,
            optimizer,
            seq_len,
            args.recurrence_steps,
            dtype,
            args.max_batch,
            reserve_bytes,
            mtp_weight=args.mtp_weight,
            logit_chunk_size=args.logit_chunk_size,
        )
        used_checkpointing = False
        if batch < 1:
            print(f"序列长度={seq_len} 不开 gradient checkpointing 时无法运行 batch=1，自动开启后重测", flush=True)
            model.cfg.gradient_checkpointing = True
            batch, peak = find_batch(
                model,
                optimizer,
                seq_len,
                args.recurrence_steps,
                dtype,
                args.max_batch,
                reserve_bytes,
                mtp_weight=args.mtp_weight,
                logit_chunk_size=args.logit_chunk_size,
            )
            used_checkpointing = batch >= 1
        if batch < 1:
            results[str(seq_len)] = {"micro_batch_size": 0, "grad_accum_steps": 0, "gradient_checkpointing": used_checkpointing}
            continue
        safe_batch = max(1, math.floor(batch * 0.85))
        grad_accum = max(1, math.ceil(args.target_tokens_per_step / (safe_batch * seq_len)))
        results[str(seq_len)] = {
            "micro_batch_size": safe_batch,
            "max_observed_micro_batch_size": batch,
            "grad_accum_steps": grad_accum,
            "tokens_per_optimizer_step": safe_batch * seq_len * grad_accum,
            "reserved_memory_gb": args.reserve_gb,
            "peak_reserved_gb": peak / 1024**3,
            "activation_memory_included": True,
            "gradient_memory_included": True,
            "optimizer_state_memory_included": True,
            "gradient_checkpointing": used_checkpointing,
            "measurement": "two accumulated forward/backward passes + clip + AdamW with initialized state",
        }
        print(
            f"序列长度={seq_len} 最大batch={batch} 安全batch={safe_batch} 梯度累积={grad_accum} "
            f"peak_reserved={peak / 1024**3:.2f}GB 预留显存={args.reserve_gb:.1f}GB，"
            f"已包含 activation/gradient/AdamW 状态，gradient_checkpointing={used_checkpointing}",
            flush=True,
        )

    config = {
        "format": "dense_rdt_120m_config_txt_v2",
        "device": torch.cuda.get_device_name(0),
        "dtype": args.dtype,
        "params": params,
        "fp8": cfg.use_fp8_linears,
        "logit_chunk_size": args.logit_chunk_size,
        "recurrence_steps_tested": args.recurrence_steps,
        "target_tokens_per_step": args.target_tokens_per_step,
        "reserved_memory_gb": args.reserve_gb,
        "activation_memory_included": True,
        "gradient_memory_included": True,
        "optimizer_state_memory_included": True,
        "measurement": "two accumulated forward/backward passes + clip + AdamW with initialized state",
        "batch_by_seq_len": results,
    }
    Path(args.out).write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"已写入 {args.out}", flush=True)


if __name__ == "__main__":
    main()
