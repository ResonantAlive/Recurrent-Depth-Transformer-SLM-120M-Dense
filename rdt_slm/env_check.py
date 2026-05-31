"""
文件作用：训练启动时打印环境健康检查，并测试 attention kernel 是否能正常跑。
这里会输出 torch、CUDA、Triton、flash-attn、Transformer Engine、GPU、BF16/FP8、SDPA 等影响 MFU 的因素。
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import warnings

import psutil
import torch
import torch.nn.functional as F

from .model import (
    FLASH_ATTN_IMPORT_ERROR,
    HAS_FLASH_ATTN2,
    HAS_TRANSFORMER_ENGINE,
    TRANSFORMER_ENGINE_IMPORT_ERROR,
)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        alt_name = name.replace("-", "_")
        if alt_name != name:
            try:
                return importlib.metadata.version(alt_name)
            except importlib.metadata.PackageNotFoundError:
                pass
        return "未安装"


def print_environment_health(
    *,
    dtype: str,
    compile_enabled: bool,
    compile_mode: str,
    gradient_checkpointing: bool,
    seq_len: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    rdt_depth: int,
    fixed_shape: bool,
) -> None:
    print("环境健康检查：", flush=True)
    print(f"  Python：{platform.python_version()} ({platform.system()} {platform.release()})", flush=True)
    print(f"  torch：{torch.__version__}", flush=True)
    print(f"  torch CUDA：{torch.version.cuda}", flush=True)
    print(f"  triton：{_pkg_version('triton')}", flush=True)
    print(f"  flash_attn：{_pkg_version('flash-attn')}，可用={HAS_FLASH_ATTN2}", flush=True)
    if FLASH_ATTN_IMPORT_ERROR:
        print(f"  flash_attn 导入失败原因：{FLASH_ATTN_IMPORT_ERROR}", flush=True)
    print(f"  transformer-engine：{_pkg_version('transformer-engine')}，可用={HAS_TRANSFORMER_ENGINE}", flush=True)
    if TRANSFORMER_ENGINE_IMPORT_ERROR:
        print(f"  transformer-engine 导入失败原因：{TRANSFORMER_ENGINE_IMPORT_ERROR}", flush=True)
    print(f"  CPU核心：物理={psutil.cpu_count(logical=False)} 逻辑={psutil.cpu_count(logical=True)}", flush=True)
    print(f"  RAM：{psutil.virtual_memory().total / 1024**3:.1f} GB", flush=True)
    print(f"  dtype：{dtype}", flush=True)
    print(f"  torch.compile：启用={compile_enabled} mode={compile_mode}", flush=True)
    print(f"  gradient checkpointing：{gradient_checkpointing}", flush=True)
    print(f"  固定shape：{fixed_shape} seq_len={seq_len} micro_batch={micro_batch_size} accum={grad_accum_steps} rdt_depth={rdt_depth}", flush=True)

    if not torch.cuda.is_available():
        print("  CUDA：不可用", flush=True)
        return

    for idx in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(idx)
        cc = torch.cuda.get_device_capability(idx)
        total_mem = torch.cuda.get_device_properties(idx).total_memory / 1024**3
        print(f"  GPU[{idx}]：{name} compute_capability=sm_{cc[0]}{cc[1]} 显存={total_mem:.1f} GB", flush=True)
        lower_name = name.lower()
        if "5090" in lower_name:
            print("  提示：RTX 5090 是 Blackwell 路线，必须使用支持 sm_120 的 PyTorch/CUDA/flash-attn 构建；建议 CUDA 12.8 起步，并验证 wheel 是否包含 Blackwell kernel。", flush=True)
        if "h800" in lower_name:
            print("  提示：H800 优先使用 CUDA 12.8 + BF16 路线；如果框架和算子栈完整支持，再评估 FP8。", flush=True)

    print(f"  BF16支持：{torch.cuda.is_bf16_supported()}", flush=True)
    print(f"  FP8 dtype：float8_e4m3fn={hasattr(torch, 'float8_e4m3fn')} float8_e5m2={hasattr(torch, 'float8_e5m2')}", flush=True)
    print(f"  真 FP8 训练路线：Transformer Engine 可用={HAS_TRANSFORMER_ENGINE}", flush=True)
    print(f"  SDPA flash enabled：{torch.backends.cuda.flash_sdp_enabled()}", flush=True)
    print(f"  SDPA mem-efficient enabled：{torch.backends.cuda.mem_efficient_sdp_enabled()}", flush=True)
    print(f"  SDPA math enabled：{torch.backends.cuda.math_sdp_enabled()}", flush=True)


def attention_sanity_check(dtype: torch.dtype) -> dict[str, bool]:
    result = {
        "sdpa_gqa_ok": False,
        "sdpa_flash_ok": False,
        "flash_attn2_ok": False,
    }
    if not torch.cuda.is_available():
        print("attention sanity：跳过，CUDA 不可用", flush=True)
        return result

    q = torch.randn(1, 4, 64, 64, device="cuda", dtype=dtype)
    k = torch.randn(1, 2, 64, 64, device="cuda", dtype=dtype)
    v = torch.randn(1, 2, 64, 64, device="cuda", dtype=dtype)
    status = []
    try:
        _ = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.cuda.synchronize()
        result["sdpa_gqa_ok"] = True
        status.append("SDPA-GQA 可运行")
    except Exception as exc:
        status.append(f"SDPA-GQA 失败：{type(exc).__name__}: {exc}")

    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                _ = F.scaled_dot_product_attention(q, k.repeat_interleave(2, dim=1), v.repeat_interleave(2, dim=1), is_causal=True)
        torch.cuda.synchronize()
        result["sdpa_flash_ok"] = True
        status.append("SDPA Flash kernel 强制测试可运行")
    except Exception as exc:
        status.append(f"SDPA Flash kernel 强制测试失败：{type(exc).__name__}: {exc}")

    if HAS_FLASH_ATTN2:
        try:
            from flash_attn import flash_attn_func

            q2 = q.transpose(1, 2).contiguous()
            k2 = k.transpose(1, 2).contiguous()
            v2 = v.transpose(1, 2).contiguous()
            _ = flash_attn_func(q2, k2, v2, dropout_p=0.0, causal=True)
            torch.cuda.synchronize()
            result["flash_attn2_ok"] = True
            status.append("FlashAttention2 GQA 可运行")
        except Exception as exc:
            status.append(f"FlashAttention2 测试失败：{type(exc).__name__}: {exc}")
    else:
        status.append("FlashAttention2 未安装，模型会使用 PyTorch SDPA")

    print("attention sanity：" + "；".join(status), flush=True)
    return result
