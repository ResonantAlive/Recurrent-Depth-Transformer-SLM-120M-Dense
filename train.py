"""
文件作用：正式训练 120M Dense-RDT SLM。
支持固定 2048 context、RDT depth 2->3->4 训练、验证集 loss、Transformer Engine FP8、FlashAttention2/SDPA、checkpoint 保存与恢复。
不要在本机直接跑正式训练；本机建议只用 --smoke 检查代码和 checkpoint 能否正常工作。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.optim import AdamW

from rdt_slm.checkpoints import CheckpointWriter, load_weights, resume_checkpoint
from rdt_slm.config import RDTConfig
from rdt_slm.data import MAX_DATA_CACHE_GB, PackedTokenDataset, ThreadedBatchPrefetcher, TokenBatch
from rdt_slm.env_check import attention_sanity_check, print_environment_health
from rdt_slm.model import (
    HAS_FLASH_ATTN2,
    te_fp8_available,
    RDTLanguageModel,
    attention_backend_name,
    count_parameters,
    transformer_engine_fp8_context,
)
from rdt_slm.tokenizer_utils import TokenizerAdapter


DEFAULT_TRAIN_DATA_DIR = "data/train_tokens"
DEFAULT_VAL_DATA_DIR = "data/val_tokens"

# 修改最终 RDT depth 时只改这里。Stage 表、动态 depth schedule、argparse 默认值都会跟随这些常量。
RDT_DEPTH_START = 2
RDT_DEPTH_MID = 3
RDT_DEPTH_FINAL = 4
RDT_DEPTH_SCHEDULE = (
    (0.00, RDT_DEPTH_START),
    (0.50, RDT_DEPTH_MID),
    (0.75, RDT_DEPTH_FINAL),
)
SEQ_LEN_SCHEDULE = (
    (0.00, 512),
    (0.35, 1024),
    (0.70, 2048),
)
RDT_DEPTH_SCHEDULE_TEXT = (
    f"0%-50%={RDT_DEPTH_START}, 50%-75%={RDT_DEPTH_MID}, 75%-100%={RDT_DEPTH_FINAL}"
)
SEQ_LEN_SCHEDULE_TEXT = "0%-35%=512, 35%-70%=1024, 70%-100%=2048"

STAGES = {
    "A": {"start_frac": 0.00, "stop_frac": 0.35, "seq_len": 512, "depth": RDT_DEPTH_START},
    "B": {"start_frac": 0.35, "stop_frac": 0.50, "seq_len": 1024, "depth": RDT_DEPTH_START},
    "C": {"start_frac": 0.50, "stop_frac": 0.70, "seq_len": 1024, "depth": RDT_DEPTH_MID},
    "D": {"start_frac": 0.70, "stop_frac": 0.75, "seq_len": 2048, "depth": RDT_DEPTH_MID},
    "E": {"start_frac": 0.75, "stop_frac": 1.00, "seq_len": 2048, "depth": RDT_DEPTH_FINAL},
}


def scheduled_value_for_progress(tokens_seen: int, total_train_tokens: int, schedule: tuple[tuple[float, int], ...]) -> int:
    progress = tokens_seen / max(1, total_train_tokens)
    value = schedule[0][1]
    for threshold, scheduled in schedule:
        if progress >= threshold:
            value = scheduled
        else:
            break
    return value


def depth_for_token_progress(tokens_seen: int, total_train_tokens: int) -> int:
    return scheduled_value_for_progress(tokens_seen, total_train_tokens, RDT_DEPTH_SCHEDULE)


def seq_len_for_token_progress(tokens_seen: int, total_train_tokens: int) -> int:
    return scheduled_value_for_progress(tokens_seen, total_train_tokens, SEQ_LEN_SCHEDULE)


def mtp_offset_for_token_progress(tokens_seen: int, total_train_tokens: int, mtp_weight: float) -> int:
    if mtp_weight <= 0.0:
        return 0
    progress = tokens_seen / max(1, total_train_tokens)
    return 2 if progress < 0.50 else 3


def apply_stage_args(args: argparse.Namespace) -> None:
    if not args.stage:
        args.stage_start_tokens = 0
        return
    stage = STAGES[args.stage]
    args.seq_len = stage["seq_len"]
    args.rdt_depth = stage["depth"]
    args.max_seq_len = max(args.max_seq_len, stage["seq_len"])
    args.use_length_schedule = False
    args.use_depth_schedule = False
    args.stage_start_tokens = int(args.total_train_tokens * stage["start_frac"])
    if args.stop_tokens <= 0:
        args.stop_tokens = int(args.total_train_tokens * stage["stop_frac"])


def cosine_lr_by_tokens(tokens_seen: int, total_tokens: int, base_lr: float, warmup_tokens: int, min_lr_ratio: float) -> float:
    tokens_seen = max(0, int(tokens_seen))
    warmup_tokens = max(1, int(warmup_tokens))
    total_tokens = max(warmup_tokens + 1, int(total_tokens))
    if tokens_seen < warmup_tokens:
        return base_lr * (tokens_seen + 1) / warmup_tokens
    progress = (tokens_seen - warmup_tokens) / max(1, total_tokens - warmup_tokens)
    progress = min(1.0, max(0.0, progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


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


def load_memory_config(path: str | None) -> dict:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    return json.loads(p.read_text(encoding="utf-8"))


def batch_settings(
    config_txt: dict,
    seq_len: int,
    fallback_micro_batch: int,
    fallback_grad_accum: int,
    target_micro_batch_tokens: int,
    target_tokens_per_step: int,
) -> tuple[int, int]:
    data = config_txt.get("batch_by_seq_len", {}).get(str(seq_len))
    if data:
        micro = int(data.get("micro_batch_size", fallback_micro_batch))
        accum = int(data.get("grad_accum_steps", fallback_grad_accum))
    else:
        micro = int(fallback_micro_batch)
        if micro <= 0:
            micro = max(1, int(target_micro_batch_tokens) // max(1, int(seq_len)))
        accum = int(fallback_grad_accum)
        if accum <= 0:
            accum = max(1, math.ceil(int(target_tokens_per_step) / max(1, micro * seq_len)))
    if micro < 1 or accum < 1:
        raise ValueError(f"seq_len={seq_len} 的 batch 配置不可用：micro_batch_size={micro}, grad_accum_steps={accum}")
    return micro, accum


def gradient_checkpointing_for_seq(config_txt: dict, seq_len: int, forced: bool) -> bool:
    if forced:
        return True
    data = config_txt.get("batch_by_seq_len", {}).get(str(seq_len), {})
    return bool(data.get("gradient_checkpointing", False))


def amp_dtype_from_name(dtype_name: str) -> torch.dtype:
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    return torch.float32


def configure_cuda_defaults() -> None:
    if not torch.cuda.is_available():
        return
    for name in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_math_sdp"):
        fn = getattr(torch.backends.cuda, name, None)
        if fn is not None:
            fn(True)


def build_weight_decay_param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    decay_params = []
    no_decay_params = []
    decay_count = 0
    no_decay_count = 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith("input_gate") or name.endswith("state_log_decay"):
            no_decay_params.append(param)
            no_decay_count += param.numel()
        else:
            decay_params.append(param)
            decay_count += param.numel()
    print(
        f"AdamW 参数组：decay_params={decay_count:,} weight_decay={weight_decay}；"
        f"no_decay_params={no_decay_count:,} weight_decay=0.0",
        flush=True,
    )
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def build_adamw(parameters, *, lr: float, weight_decay: float, device: torch.device) -> AdamW:
    has_param_groups = isinstance(parameters, list) and len(parameters) > 0 and isinstance(parameters[0], dict)
    kwargs = dict(lr=lr, betas=(0.9, 0.95), eps=1e-8)
    if not has_param_groups:
        kwargs["weight_decay"] = weight_decay
    if device.type == "cuda":
        try:
            return AdamW(parameters, **kwargs, fused=True)
        except (RuntimeError, TypeError) as exc:
            print(f"警告：fused AdamW 不可用，回退到普通 AdamW：{type(exc).__name__}: {exc}", flush=True)
    return AdamW(parameters, **kwargs)


def validate_positive_args(args: argparse.Namespace) -> None:
    positive_ints = {
        "total_steps": args.total_steps,
        "total_train_tokens": args.total_train_tokens,
        "stop_tokens": args.stop_tokens if args.stop_tokens > 0 else args.total_train_tokens,
        "seq_len": args.seq_len,
        "rdt_depth": args.rdt_depth,
        "rdt_depth_max": args.rdt_depth_max,
        "target_micro_batch_tokens": args.target_micro_batch_tokens,
        "target_tokens_per_step": args.target_tokens_per_step,
        "warmup_tokens": args.warmup_tokens,
        "seq_change_delay_steps": args.seq_change_delay_steps,
        "seq_change_max_delay_steps": args.seq_change_max_delay_steps,
        "log_every": args.log_every,
        "val_every": args.val_every,
        "val_batches": args.val_batches,
        "keep_last": args.keep_last,
        "ffn_hidden_size": args.ffn_hidden_size,
    }
    for name, value in positive_ints.items():
        if int(value) < 1:
            raise ValueError(f"--{name} 必须 >= 1")
    if args.micro_batch_size < 0:
        raise ValueError("--micro_batch_size 必须 >= 0")
    if args.grad_accum_steps < 0:
        raise ValueError("--grad_accum_steps 必须 >= 0")
    if args.stop_tokens < 0:
        raise ValueError("--stop_tokens 必须 >= 0")
    if args.grad_clip < 0:
        raise ValueError("--grad_clip 必须 >= 0")
    if args.save_every < 0:
        raise ValueError("--save_every 必须 >= 0")
    if args.prefetch_batches < 0:
        raise ValueError("--prefetch_batches 必须 >= 0")
    if args.prefetch_workers < 1:
        raise ValueError("--prefetch_workers 必须 >= 1")
    if args.cpu_workers < 1:
        raise ValueError("--cpu_workers 必须 >= 1")
    if args.data_cache_gb < 0 or args.val_data_cache_gb < 0:
        raise ValueError("--data_cache_gb 和 --val_data_cache_gb 必须 >= 0")
    if args.data_cache_gb + args.val_data_cache_gb > MAX_DATA_CACHE_GB:
        raise ValueError(f"训练集和验证集缓存总量不能超过 {MAX_DATA_CACHE_GB:.0f}GB")
    if args.data_cache_block_mb < 1:
        raise ValueError("--data_cache_block_mb 必须 >= 1")
    if args.seq_change_delay_steps < 0 or args.seq_change_max_delay_steps < args.seq_change_delay_steps:
        raise ValueError("--seq_change_max_delay_steps 必须 >= --seq_change_delay_steps >= 0")
    if args.seq_change_grad_threshold <= 0:
        raise ValueError("--seq_change_grad_threshold 必须为正数")
    if args.use_depth_schedule and args.rdt_depth_max < RDT_DEPTH_START:
        raise ValueError(f"--rdt_depth_max 必须 >= {RDT_DEPTH_START}")
    if not 0.0 <= args.min_lr_ratio <= 1.0:
        raise ValueError("--min_lr_ratio 必须在 [0, 1] 范围内")
    if args.lr <= 0:
        raise ValueError("--lr 必须为正数")
    if args.mtp_weight < 0:
        raise ValueError("--mtp_weight 不能为负数")
    if args.val_batch_size < 0:
        raise ValueError("--val_batch_size 必须 >= 0")


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    path: Path,
    device: torch.device,
) -> tuple[int, int, int | None, int | None]:
    if path.is_dir():
        model_state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=False)
        trainer_state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
        if "tokens_seen" not in trainer_state:
            raise ValueError("Pretraining resume requires a pretraining checkpoint")
        load_weights(unwrap_model(model), model_state)
        optimizer.load_state_dict(trainer_state["optimizer"])
        if trainer_state.get("scaler"):
            scaler.load_state_dict(trainer_state["scaler"])
        if "rng_cpu" in trainer_state:
            torch.random.set_rng_state(trainer_state["rng_cpu"])
        if device.type == "cuda" and trainer_state.get("rng_cuda"):
            torch.cuda.set_rng_state_all(trainer_state["rng_cuda"])
        return (
            int(trainer_state["step"]) + 1,
            int(trainer_state.get("tokens_seen", 0)),
            trainer_state.get("current_seq_len"),
            trainer_state.get("current_depth"),
        )

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    load_weights(unwrap_model(model), ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    if "rng_cpu" in ckpt:
        torch.random.set_rng_state(ckpt["rng_cpu"])
    if device.type == "cuda" and ckpt.get("rng_cuda"):
        torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
    return int(ckpt["step"]) + 1, int(ckpt.get("tokens_seen", 0)), ckpt.get("current_seq_len"), ckpt.get("current_depth")


class SyntheticDataset:
    def __init__(self, vocab_size: int, seed: int):
        self.vocab_size = vocab_size
        self.seed = seed

    def sample_batch(self, batch_size: int, seq_len: int, device: torch.device, mtp_offset: int = 0, seed: int | None = None) -> TokenBatch:
        rng = torch.Generator(device=device).manual_seed(self.seed if seed is None else seed)
        max_offset = max(1, int(mtp_offset))
        x = torch.randint(
            0,
            self.vocab_size,
            (batch_size, seq_len + max_offset),
            generator=rng,
            device=device,
        )
        mtp_labels = x[:, max_offset : max_offset + seq_len].contiguous() if mtp_offset > 1 else None
        return TokenBatch(
            input_ids=x[:, :seq_len].contiguous(),
            labels=x[:, 1 : seq_len + 1].contiguous(),
            mtp_labels=mtp_labels,
        )


def build_config(args: argparse.Namespace, vocab_size: int) -> RDTConfig:
    if args.smoke:
        return RDTConfig(
            vocab_size=vocab_size,
            max_seq_len=args.smoke_seq_len,
            d_model=128,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            ffn_hidden_size=256,
            gradient_checkpointing=False,
            use_flash_attn=args.use_flash_attn,
            use_fp8_linears=args.use_fp8_linears,
            use_mtp_head=args.mtp_weight > 0.0,
        )
    max_seq_len = args.max_seq_len
    if max_seq_len <= 0:
        max_seq_len = 2048 if args.use_length_schedule else args.seq_len
    max_seq_len = max(max_seq_len, args.seq_len)
    return RDTConfig(
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        ffn_hidden_size=args.ffn_hidden_size,
        gradient_checkpointing=args.gradient_checkpointing,
        use_flash_attn=args.use_flash_attn,
        use_fp8_linears=args.use_fp8_linears,
        use_mtp_head=args.mtp_weight > 0.0,
    )


def estimated_train_flops_per_token(cfg: RDTConfig, recurrence_steps: int, seq_len: int, mtp: bool = False) -> float:
    params = cfg.vocab_size * cfg.d_model * (1 + int(mtp))
    head_dim = cfg.d_model // cfg.n_heads
    qkv_params = cfg.d_model * (cfg.n_heads + 2 * cfg.n_kv_heads) * head_dim
    attn_params = qkv_params + cfg.n_heads * head_dim * cfg.d_model
    dense_ffn_params = 3 * cfg.d_model * cfg.ffn_hidden_size
    params += recurrence_steps * cfg.n_layers * (attn_params + dense_ffn_params)
    attn_quadratic = recurrence_steps * cfg.n_layers * 6.0 * (seq_len + 1) * cfg.n_heads * head_dim
    return 6.0 * params + attn_quadratic


def safe_ppl(loss_value: float) -> float:
    if not math.isfinite(loss_value) or loss_value > 50.0:
        return float("inf")
    return math.exp(loss_value)


@torch.no_grad()
def run_validation(
    model: torch.nn.Module,
    dataset,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    dtype_name: str,
    seq_len: int,
    recurrence_steps: int,
    micro_batch: int,
    val_batches: int,
    mtp_offset: int,
    mtp_weight: float,
    logit_chunk_size: int,
    use_fp8_linears: bool,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    totals = torch.zeros(3, device=device)
    rng = torch.Generator().manual_seed(42)
    for i in range(val_batches):
        kwargs = {"seed": dataset.seed + i} if isinstance(dataset, SyntheticDataset) else {"rng": rng}
        batch = dataset.sample_batch(micro_batch, seq_len, device, mtp_offset=mtp_offset, **kwargs)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if device.type == "cuda" and amp_dtype != torch.float32
            else nullcontext()
        )
        with autocast_ctx, transformer_engine_fp8_context(use_fp8_linears):
            out = model(
                batch.input_ids,
                batch.labels,
                recurrence_steps=recurrence_steps,
                return_logits=False,
                mtp_labels=batch.mtp_labels,
                mtp_weight=mtp_weight,
                logit_chunk_size=logit_chunk_size,
            )
        totals += torch.stack([out["loss"], out["main_loss"], out["mtp_loss"]])
    model.train(was_training)
    return dict(zip(("loss", "main_loss", "mtp_loss"), (totals / val_batches).tolist()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=DEFAULT_TRAIN_DATA_DIR)
    parser.add_argument("--val_data_dir", default=DEFAULT_VAL_DATA_DIR)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--sync_checkpoint", action="store_true")
    parser.add_argument("--config_txt", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--resume_latest", action="store_true")
    parser.add_argument("--total_steps", type=int, default=100000)
    parser.add_argument("--total_train_tokens", type=int, default=2_000_000_000)
    parser.add_argument("--stop_tokens", type=int, default=0, help="达到该累计 token 数后停止；0 表示使用 total_train_tokens 或 stage 终点")
    parser.add_argument("--stage", choices=list(STAGES), default=None, help="固定阶段训练：A=512/d2, B=1024/d2, C=1024/d3, D=2048/d3, E=2048/d4")
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--max_seq_len", type=int, default=2048, help="120M 默认固定 2048 context")
    parser.add_argument("--rdt_depth", type=int, default=RDT_DEPTH_START, help="关闭 depth schedule 时使用的固定 RDT depth")
    parser.add_argument("--rdt_depth_max", type=int, default=RDT_DEPTH_FINAL)
    parser.add_argument("--use_length_schedule", dest="use_length_schedule", action="store_true", default=False)
    parser.add_argument("--disable_length_schedule", dest="use_length_schedule", action="store_false")
    parser.add_argument("--use_depth_schedule", dest="use_depth_schedule", action="store_true", default=True)
    parser.add_argument("--disable_depth_schedule", dest="use_depth_schedule", action="store_false")
    parser.add_argument("--seq_change_delay_steps", type=int, default=300)
    parser.add_argument("--seq_change_max_delay_steps", type=int, default=400)
    parser.add_argument("--seq_change_grad_threshold", type=float, default=6.5)
    parser.add_argument("--micro_batch_size", type=int, default=0)
    parser.add_argument("--target_micro_batch_tokens", type=int, default=32768)
    parser.add_argument("--target_tokens_per_step", type=int, default=262144)
    parser.add_argument("--grad_accum_steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--warmup_tokens", type=int, default=100_000_000)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--val_every", type=int, default=100)
    parser.add_argument("--val_batches", type=int, default=8)
    parser.add_argument("--val_batch_size", type=int, default=0)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--keep_last", type=int, default=3)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile_mode", choices=["reduce-overhead", "max-autotune", "default"], default="reduce-overhead")
    parser.add_argument("--compile_cudagraphs", dest="compile_cudagraphs", action="store_true", default=False)
    parser.add_argument("--disable_compile_cudagraphs", dest="compile_cudagraphs", action="store_false")
    parser.add_argument("--use_flash_attn", dest="use_flash_attn", action="store_true", default=True)
    parser.add_argument("--disable_flash_attn", dest="use_flash_attn", action="store_false")
    parser.add_argument("--use_fp8_linears", dest="use_fp8_linears", action="store_true", default=True)
    parser.add_argument("--disable_fp8_linears", dest="use_fp8_linears", action="store_false")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--cpu_workers", type=int, default=15)
    parser.add_argument("--prefetch_batches", type=int, default=32)
    parser.add_argument("--prefetch_workers", type=int, default=15)
    parser.add_argument("--disable_prefetch", action="store_true")
    parser.add_argument("--data_cache_gb", type=float, default=60.0)
    parser.add_argument("--val_data_cache_gb", type=float, default=0.0)
    parser.add_argument("--data_cache_block_mb", type=int, default=64)
    parser.add_argument("--logit_chunk_size", type=int, default=8192)
    parser.add_argument("--loss_finite_check_every", type=int, default=0, help="兼容旧命令；现在每步与梯度共同检查")
    parser.add_argument("--mtp_weight", type=float, default=0.0)
    parser.add_argument("--d_model", type=int, default=1024)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=16)
    parser.add_argument("--n_kv_heads", type=int, default=4)
    parser.add_argument("--ffn_hidden_size", "--ffn_dim", "--expert_hidden_size", dest="ffn_hidden_size", type=int, default=2816)
    parser.add_argument("--peak_tflops", type=float, default=0.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke_steps", type=int, default=2)
    parser.add_argument("--smoke_seq_len", type=int, default=64)
    args = parser.parse_args()
    apply_stage_args(args)
    validate_positive_args(args)

    if args.use_fp8_linears and not te_fp8_available():
        print("警告：当前环境不支持 Transformer Engine FP8，已关闭 FP8 Linear；当前不会使用伪 FP8。", flush=True)
        args.use_fp8_linears = False
    if not args.smoke and not args.tokenizer:
        raise SystemExit("真实训练必须提供 --tokenizer；默认训练数据目录为 data/train_tokens，验证数据目录为 data/val_tokens")

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, int(args.cpu_workers)))
    try:
        torch.set_num_interop_threads(max(1, min(4, int(args.cpu_workers) // 4)))
    except RuntimeError:
        pass
    enable_tf32()
    configure_cuda_defaults()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    if not args.smoke and device.type != "cuda":
        raise RuntimeError("真实训练需要 CUDA")

    amp_dtype = amp_dtype_from_name(args.dtype)
    if device.type == "cuda" and args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 CUDA 设备不支持 BF16；请改用 --dtype fp16 或 fp32")

    out_dir = Path(args.out_dir or ("runs/smoke" if args.smoke else "runs/dense_rdt_120m"))
    out_dir.mkdir(parents=True, exist_ok=True)
    config_txt = load_memory_config(args.config_txt)

    if args.smoke:
        config_txt = {}
        args.peak_tflops = 0
        vocab_size = 1024
        dataset = SyntheticDataset(vocab_size, args.seed + 1)
        val_dataset = SyntheticDataset(vocab_size, args.seed + 2)
        args.total_steps = max(1, args.smoke_steps)
        args.total_train_tokens = args.total_steps * 2 * args.smoke_seq_len * 2
        args.stop_tokens = args.total_train_tokens
        args.micro_batch_size = 2
        args.grad_accum_steps = 2
        args.seq_len = args.smoke_seq_len
        args.rdt_depth = 2
        args.use_depth_schedule = False
        args.use_length_schedule = False
        print("模式：冒烟训练，不读取真实数据，不启动正式训练", flush=True)
    else:
        tok = TokenizerAdapter(args.tokenizer)
        vocab_size = tok.vocab_size
        dataset = PackedTokenDataset(args.data_dir, cache_gb=args.data_cache_gb, cache_block_mb=args.data_cache_block_mb)
        val_dataset = PackedTokenDataset(args.val_data_dir, cache_gb=args.val_data_cache_gb, cache_block_mb=args.data_cache_block_mb)
        meta_vocab = dataset.meta.get("vocab_size")
        val_meta_vocab = val_dataset.meta.get("vocab_size")
        if meta_vocab is not None and int(meta_vocab) != vocab_size:
            raise ValueError(f"训练数据 vocab_size={meta_vocab} 与 tokenizer vocab_size={vocab_size} 不一致")
        if val_meta_vocab is not None and int(val_meta_vocab) != vocab_size:
            raise ValueError(f"验证数据 vocab_size={val_meta_vocab} 与 tokenizer vocab_size={vocab_size} 不一致")
        print(f"训练 token 数：{len(dataset.tokens):,}", flush=True)
        print(f"验证 token 数：{len(val_dataset.tokens):,}", flush=True)
        print(f"训练数据缓存：{dataset.cache_info()}", flush=True)
        print(f"验证数据缓存：{val_dataset.cache_info()}", flush=True)

    cfg = build_config(args, vocab_size)
    if config_txt.get("format") == "dense_rdt_120m_config_txt_v2" and device.type == "cuda":
        expected = {"device": torch.cuda.get_device_name(device), "dtype": args.dtype,
                    "fp8": cfg.use_fp8_linears, "logit_chunk_size": args.logit_chunk_size}
        mismatch = [k for k, value in expected.items() if config_txt.get(k) != value]
        if mismatch:
            raise RuntimeError(f"显存配置不匹配 {mismatch}，请用 RUN_MEMORY_TEST=1 重测")
    fixed_seq_len = args.seq_len
    fixed_rdt_depth = args.rdt_depth
    if fixed_seq_len > cfg.max_seq_len:
        raise ValueError(f"--seq_len={fixed_seq_len} 超过模型 max_seq_len={cfg.max_seq_len}")
    if hasattr(dataset, "tokens"):
        required_seq_len = cfg.max_seq_len if args.use_length_schedule else fixed_seq_len
        if len(dataset.tokens) < required_seq_len + 4:
            raise ValueError(f"训练 token 数必须至少为 {required_seq_len + 4}，当前只有 {len(dataset.tokens)}")
        if len(val_dataset.tokens) < required_seq_len + 4:
            raise ValueError(f"验证 token 数必须至少为 {required_seq_len + 4}，当前只有 {len(val_dataset.tokens)}")

    model = RDTLanguageModel(cfg).to(device)
    if config_txt.get("params", count_parameters(model)) != count_parameters(model):
        raise ValueError("显存配置的模型参数量不匹配，请重新运行 memory_test.py")
    if device.type == "cuda" and amp_dtype != torch.float32:
        model.set_rope_dtype(amp_dtype)
    raw_model = model
    optimizer = build_adamw(
        build_weight_decay_param_groups(model, args.weight_decay),
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and args.dtype == "fp16"))

    compile_enabled = False
    if args.compile and device.type == "cuda":
        if importlib.util.find_spec("triton") is None:
            print("警告：未找到可用 Triton，已跳过 torch.compile", flush=True)
        else:
            compile_enabled = True
            if not args.compile_cudagraphs:
                try:
                    import torch._inductor.config as inductor_config

                    inductor_config.triton.cudagraphs = False
                except Exception as exc:
                    print(f"警告：关闭 Inductor cudagraphs 配置失败：{type(exc).__name__}: {exc}", flush=True)
            print(
                f"torch.compile：已启用 mode={args.compile_mode}，"
                f"cudagraphs={args.compile_cudagraphs}，首次 step 会较慢",
                flush=True,
            )
            model = torch.compile(model, mode=args.compile_mode)

    start_step = 0
    tokens_seen = 0
    restored_seq_len = None
    restored_depth = None
    resume_path = resume_checkpoint(out_dir, args.resume, args.resume_latest)
    if resume_path is not None:
        start_step, tokens_seen, restored_seq_len, restored_depth = load_checkpoint(model, optimizer, scaler, resume_path, device)
        print(f"已从 checkpoint 恢复：{resume_path}，继续 step={start_step}，tokens_seen={tokens_seen:,}", flush=True)

    if not args.smoke and args.stage and tokens_seen < args.stage_start_tokens:
        raise RuntimeError(
            f"当前 stage={args.stage} 设计起点为 tokens_seen>={args.stage_start_tokens:,}，"
            f"但当前 checkpoint tokens_seen={tokens_seen:,}。请先完成前一阶段。"
        )
    if args.use_length_schedule or args.use_depth_schedule:
        print("警告：已启用动态 schedule，shape/depth 会变化，不利于 CUDA Graph 和 torch.compile 复用", flush=True)
    if args.use_depth_schedule:
        print(f"RDT depth schedule：{RDT_DEPTH_SCHEDULE_TEXT}", flush=True)
    if args.use_length_schedule:
        print(f"Seq len schedule：{SEQ_LEN_SCHEDULE_TEXT}", flush=True)
    if args.stage:
        stage = STAGES[args.stage]
        print(
            f"固定阶段训练：stage={args.stage}, token范围={stage['start_frac']:.0%}-{stage['stop_frac']:.0%}, "
            f"seq_len={args.seq_len}, depth={args.rdt_depth}, stop_tokens={args.stop_tokens:,}",
            flush=True,
        )
    if args.mtp_weight > 0.0:
        print("MTP：已启用，辅助 loss 前 50% 预测 input+2，后 50% 预测 input+3；MTP 使用独立输出头", flush=True)
    else:
        print("MTP：默认关闭，用于保持约 120M 参数量；开启会额外增加 vocab_size*d_model 参数", flush=True)
    print("稳定性：RoPE cache 保持 FP32；RMSNorm/input_gate/state_log_decay 等一维参数不做 weight decay", flush=True)

    display_seq_len = (restored_seq_len or seq_len_for_token_progress(tokens_seen, args.total_train_tokens)) if args.use_length_schedule else fixed_seq_len
    display_depth = (restored_depth or min(args.rdt_depth_max, depth_for_token_progress(tokens_seen, args.total_train_tokens))) if args.use_depth_schedule else fixed_rdt_depth
    display_micro, display_accum = batch_settings(
        config_txt,
        display_seq_len,
        args.micro_batch_size,
        args.grad_accum_steps,
        args.target_micro_batch_tokens,
        args.target_tokens_per_step,
    )
    raw_model.set_gradient_checkpointing(gradient_checkpointing_for_seq(config_txt, display_seq_len, args.gradient_checkpointing))

    print_environment_health(
        dtype=args.dtype,
        compile_enabled=compile_enabled,
        compile_mode=args.compile_mode,
        gradient_checkpointing=raw_model.cfg.gradient_checkpointing,
        seq_len=display_seq_len,
        micro_batch_size=display_micro,
        grad_accum_steps=display_accum,
        rdt_depth=display_depth,
        fixed_shape=not (args.use_length_schedule or args.use_depth_schedule),
    )
    with torch.random.fork_rng():
        attention_status = attention_sanity_check(amp_dtype if amp_dtype != torch.float32 else torch.bfloat16)
    if cfg.use_flash_attn and HAS_FLASH_ATTN2 and not attention_status.get("flash_attn2_ok", False):
        raw_model.set_use_flash_attn(False)
        cfg.use_flash_attn = False
        print("警告：FlashAttention2 导入成功但 sanity 运行失败，已自动降级到 PyTorch SDPA", flush=True)

    print(f"设备：{device}", flush=True)
    print(f"注意力后端：{attention_backend_name(cfg.use_flash_attn)}", flush=True)
    print(
        f"FP8 Linear：{cfg.use_fp8_linears}（仅 Transformer Engine 真 FP8；QKV/O 与 Dense FFN；RMSNorm/attention softmax/loss/optimizer 不使用 FP8）",
        flush=True,
    )
    print(f"参数量：{count_parameters(raw_model):,}", flush=True)
    print(f"配置：d_model={cfg.d_model}, layers={cfg.n_layers}, heads={cfg.n_heads}/{cfg.n_kv_heads}, dense_ffn_hidden={cfg.ffn_hidden_size}", flush=True)

    stop_tokens = args.stop_tokens if args.stop_tokens > 0 else args.total_train_tokens
    if args.stage and start_step >= args.total_steps and tokens_seen < stop_tokens:
        raise RuntimeError("阶段尚未完成，请增加 --total_steps")
    if start_step >= args.total_steps or tokens_seen >= stop_tokens:
        print(
            f"无需继续训练：start_step={start_step}, total_steps={args.total_steps}, "
            f"tokens_seen={tokens_seen:,}, stop_tokens={stop_tokens:,}",
            flush=True,
        )
        return

    model.train()
    writer = CheckpointWriter(args.sync_checkpoint)
    logged_flops = 0.0
    rolling_loss = torch.zeros((), device=device, dtype=torch.float32)
    rolling_main_loss = torch.zeros((), device=device, dtype=torch.float32)
    rolling_mtp_loss = torch.zeros((), device=device, dtype=torch.float32)
    rolling_count = 0
    logged_tokens = 0
    last_time = time.perf_counter()
    last_saved_step = None
    current_seq_len = display_seq_len
    current_depth = display_depth
    pending_seq_len = None
    pending_seq_step = None
    last_grad_norm = 0.0
    final_step = start_step - 1
    prefetcher: ThreadedBatchPrefetcher | None = None
    prefetch_shape: tuple[int, int, int] | None = None

    def close_prefetcher() -> None:
        nonlocal prefetcher, prefetch_shape
        if prefetcher is not None:
            prefetcher.close()
        prefetcher = None
        prefetch_shape = None

    def get_train_batch(micro_batch: int, seq_len: int, mtp_offset: int, step_seed: int) -> TokenBatch:
        nonlocal prefetcher, prefetch_shape
        if isinstance(dataset, SyntheticDataset):
            return dataset.sample_batch(micro_batch, seq_len, device, mtp_offset=mtp_offset, seed=dataset.seed + step_seed)
        if args.disable_prefetch or args.prefetch_batches <= 0:
            train_rng = torch.Generator().manual_seed(args.seed + 1000003 + step_seed)
            return dataset.sample_batch(micro_batch, seq_len, device, rng=train_rng, mtp_offset=mtp_offset)
        shape = (micro_batch, seq_len, mtp_offset)
        if prefetcher is None or prefetch_shape != shape:
            close_prefetcher()
            print(
                f"数据预取器：启动 shape=mb{micro_batch}/seq{seq_len}/mtp{mtp_offset} "
                f"workers={args.prefetch_workers} queue={args.prefetch_batches}",
                flush=True,
            )
            prefetcher = ThreadedBatchPrefetcher(
                dataset,
                batch_size=micro_batch,
                seq_len=seq_len,
                device=device,
                seed=args.seed + 1000003 + step_seed,
                seed_stride=micro_batch * seq_len,
                mtp_offset=mtp_offset,
                prefetch_batches=args.prefetch_batches,
                num_workers=args.prefetch_workers,
            )
            prefetch_shape = shape
        return prefetcher.next()

    updating = False

    def save(reason):
        nonlocal last_saved_step
        if final_step < start_step or final_step == last_saved_step or updating:
            return
        writer.save(out_dir, model, optimizer, scaler, final_step, cfg, args.keep_last,
                    args.tokenizer, reason, tokens_seen=tokens_seen,
                    current_seq_len=current_seq_len, current_depth=current_depth)
        last_saved_step = final_step

    try:
        overflow_retries = 0
        while final_step + 1 < args.total_steps:
            step = final_step + 1
            writer.check()
            if tokens_seen >= stop_tokens:
                print(f"达到目标 token 数，停止训练：tokens_seen={tokens_seen:,}, stop_tokens={stop_tokens:,}", flush=True)
                break

            desired_depth = min(args.rdt_depth_max, depth_for_token_progress(tokens_seen, args.total_train_tokens)) if args.use_depth_schedule else fixed_rdt_depth
            depth_change_now = desired_depth != current_depth
            current_depth = desired_depth

            if args.use_length_schedule:
                desired_seq_len = seq_len_for_token_progress(tokens_seen, args.total_train_tokens)
                if pending_seq_len is not None and pending_seq_step is not None:
                    delay = step - pending_seq_step
                    if delay >= args.seq_change_max_delay_steps or (delay >= args.seq_change_delay_steps and last_grad_norm <= args.seq_change_grad_threshold):
                        print(
                            f"应用延迟 seq_len 切换：{current_seq_len} -> {pending_seq_len}，"
                            f"delay={delay} step，last_grad_norm={last_grad_norm:.3f}",
                            flush=True,
                        )
                        current_seq_len = pending_seq_len
                        pending_seq_len = None
                        pending_seq_step = None
                        close_prefetcher()
                    elif desired_seq_len != pending_seq_len:
                        print(f"更新待切换 seq_len：{pending_seq_len} -> {desired_seq_len}，继续等待稳定窗口", flush=True)
                        pending_seq_len = desired_seq_len
                if desired_seq_len != current_seq_len and desired_seq_len != pending_seq_len:
                    if depth_change_now:
                        pending_seq_len = desired_seq_len
                        pending_seq_step = step
                        print(
                            f"seq_len 切换与 depth 切换撞车，延迟 seq_len/batch："
                            f"target_seq_len={desired_seq_len}, current_seq_len={current_seq_len}, step={step}",
                            flush=True,
                        )
                    else:
                        print(f"应用 seq_len 切换：{current_seq_len} -> {desired_seq_len}，tokens_seen={tokens_seen:,}", flush=True)
                        current_seq_len = desired_seq_len
                        close_prefetcher()
            else:
                current_seq_len = fixed_seq_len

            seq_len = current_seq_len
            recurrence_steps = current_depth
            micro_batch, grad_accum = batch_settings(
                config_txt,
                seq_len,
                args.micro_batch_size,
                args.grad_accum_steps,
                args.target_micro_batch_tokens,
                args.target_tokens_per_step,
            )
            gc_enabled = gradient_checkpointing_for_seq(config_txt, seq_len, args.gradient_checkpointing)
            if raw_model.cfg.gradient_checkpointing != gc_enabled:
                raw_model.set_gradient_checkpointing(gc_enabled)
                print(f"gradient checkpointing 切换为 {gc_enabled}，seq_len={seq_len}", flush=True)
            val_micro_batch = args.val_batch_size if args.val_batch_size > 0 else micro_batch
            mtp_offset = mtp_offset_for_token_progress(tokens_seen, args.total_train_tokens, args.mtp_weight)

            lr = cosine_lr_by_tokens(tokens_seen, args.total_train_tokens, args.lr, args.warmup_tokens, args.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device, dtype=torch.float32)
            step_main_loss = torch.zeros((), device=device, dtype=torch.float32)
            step_mtp_loss = torch.zeros((), device=device, dtype=torch.float32)
            for micro_step in range(grad_accum):
                batch = get_train_batch(micro_batch, seq_len, mtp_offset, tokens_seen + micro_step * micro_batch * seq_len)
                autocast_ctx = (
                    torch.autocast(device_type="cuda", dtype=amp_dtype)
                    if device.type == "cuda" and amp_dtype != torch.float32
                    else nullcontext()
                )
                with autocast_ctx, transformer_engine_fp8_context(cfg.use_fp8_linears):
                    out = model(
                        batch.input_ids,
                        batch.labels,
                        recurrence_steps=recurrence_steps,
                        return_logits=False,
                        mtp_labels=batch.mtp_labels,
                        mtp_weight=args.mtp_weight,
                        logit_chunk_size=args.logit_chunk_size,
                    )
                    raw_loss = out["loss"]
                    loss = raw_loss / grad_accum
                scaler.scale(loss).backward()
                step_loss = step_loss + loss.detach().float()
                step_main_loss = step_main_loss + out["main_loss"].detach().float() / grad_accum
                step_mtp_loss = step_mtp_loss + out["mtp_loss"].detach().float() / grad_accum

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            max_norm = args.grad_clip if args.grad_clip > 0 else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            last_grad_norm, loss_value = torch.stack((grad_norm.float(), step_loss)).tolist()
            if not math.isfinite(last_grad_norm) or not math.isfinite(loss_value):
                optimizer.zero_grad(set_to_none=True)
                overflow_retries += 1
                if not scaler.is_enabled() or not math.isfinite(loss_value) or overflow_retries > 16:
                    raise FloatingPointError(f"step={step} loss={loss_value} grad_norm={last_grad_norm}")
                scaler.update()
                print(f"FP16 overflow: retry step={step} ({overflow_retries}/16)", flush=True)
                close_prefetcher()
                continue
            overflow_retries = 0
            updating = True
            scaler.step(optimizer)
            scaler.update()

            tokens_this_step = micro_batch * seq_len * grad_accum
            tokens_seen += tokens_this_step
            logged_tokens += tokens_this_step
            final_step = step
            updating = False
            logged_flops += tokens_this_step * estimated_train_flops_per_token(cfg, recurrence_steps, seq_len, mtp_offset > 1)

            rolling_loss += step_loss
            rolling_main_loss += step_main_loss
            rolling_mtp_loss += step_mtp_loss
            rolling_count += 1

            should_log = step % args.log_every == 0 or step % args.val_every == 0 or args.smoke
            if should_log:
                if device.type == "cuda":
                    torch.cuda.current_stream().synchronize()
                now = time.perf_counter()
                dt = max(1e-6, now - last_time)
                tok_s = logged_tokens / dt
                mfu_text = ""
                if device.type == "cuda":
                    peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
                    mfu_text = f" peak_alloc={peak_gib:.2f}GiB"
                if args.peak_tflops > 0:
                    flops = logged_flops / dt
                    mfu = flops / (args.peak_tflops * 1e12)
                    mfu_text += f" mfu={mfu * 100:.2f}%"
                remaining_tokens = max(0, stop_tokens - tokens_seen)
                eta_hours = remaining_tokens / max(tok_s, 1e-6) / 3600.0
                avg_loss = float((rolling_loss / max(1, rolling_count)).item())
                avg_main = float((rolling_main_loss / max(1, rolling_count)).item())
                avg_mtp = float((rolling_mtp_loss / max(1, rolling_count)).item())
                val_text = ""
                if step % args.val_every == 0 or args.smoke:
                    val_stats = run_validation(
                        model,
                        val_dataset,
                        device=device,
                        amp_dtype=amp_dtype,
                        dtype_name=args.dtype,
                        seq_len=seq_len,
                        recurrence_steps=recurrence_steps,
                        micro_batch=val_micro_batch,
                        val_batches=args.val_batches,
                        mtp_offset=mtp_offset,
                        mtp_weight=args.mtp_weight,
                        logit_chunk_size=args.logit_chunk_size,
                        use_fp8_linears=cfg.use_fp8_linears,
                    )
                    val_text = (
                        f" val_loss={val_stats['loss']:.4f} val_main={val_stats['main_loss']:.4f} "
                        f"val_ppl={safe_ppl(val_stats['main_loss']):.2f}"
                    )
                    last_time = time.perf_counter()
                else:
                    last_time = now
                print(
                    f"step={step} loss={avg_loss:.4f} main={avg_main:.4f} mtp={avg_mtp:.4f} "
                    f"ppl={safe_ppl(avg_main):.2f}{val_text} lr={lr:.2e} "
                    f"seq={seq_len} recur={recurrence_steps} mb={micro_batch} accum={grad_accum} "
                    f"mtp_offset={mtp_offset} gc={raw_model.cfg.gradient_checkpointing} "
                    f"grad_norm={last_grad_norm:.3f} tokens_seen={tokens_seen:,} tok/s={tok_s:.0f} "
                    f"eta={eta_hours:.2f}h{mfu_text}",
                    flush=True,
                )
                rolling_loss = torch.zeros((), device=device, dtype=torch.float32)
                rolling_main_loss = torch.zeros((), device=device, dtype=torch.float32)
                rolling_mtp_loss = torch.zeros((), device=device, dtype=torch.float32)
                rolling_count = 0
                logged_tokens = 0
                logged_flops = 0.0

            if args.save_every > 0 and step > 0 and step % args.save_every == 0:
                save("periodic")
            if tokens_seen >= stop_tokens:
                print(f"达到目标 token 数，停止训练：tokens_seen={tokens_seen:,}, stop_tokens={stop_tokens:,}", flush=True)
                break
        save("final")
    except BaseException as exc:
        if updating:
            print("更新未完成，保留上次完整 checkpoint", flush=True)
        else:
            save(f"exception:{type(exc).__name__}")
        raise
    finally:
        try:
            writer.close()
        finally:
            close_prefetcher()
            if hasattr(dataset, "close"):
                dataset.close()
            if hasattr(val_dataset, "close"):
                val_dataset.close()

    if final_step < start_step:
        raise RuntimeError("没有成功的 optimizer step")
    if args.stage and tokens_seen < stop_tokens:
        raise RuntimeError("阶段尚未完成，请增加 --total_steps 并续训")


if __name__ == "__main__":
    main()
