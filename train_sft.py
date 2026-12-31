"""
文件作用：从预训练 checkpoint 初始化 120M Dense-RDT 模型，并在 PrepareSFT.py 生成的 ChatML 数据上做全参 SFT。
训练输出保存为 Hugging Face 仓库风格 checkpoint，默认独立写入 runs/dense_rdt_120m_sft，避免覆盖预训练主线。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import itertools
import math
import time
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rdt_slm.checkpoints import CheckpointWriter, load_weights, resume_checkpoint
from rdt_slm.config import RDTConfig
from rdt_slm.env_check import attention_sanity_check, print_environment_health
from rdt_slm.model import (
    HAS_FLASH_ATTN2,
    te_fp8_available,
    RDTLanguageModel,
    attention_backend_name,
    count_parameters,
    transformer_engine_fp8_context,
)
from train import (
    build_adamw,
    build_weight_decay_param_groups,
    configure_cuda_defaults,
    enable_tf32,
    estimated_train_flops_per_token,
    safe_ppl,
    unwrap_model,
)


IGNORE_INDEX = -100


class SFTNumpyDataset(Dataset):
    def __init__(self, data_dir: str | Path, split: str):
        data_dir = Path(data_dir)
        self.input_ids = np.load(data_dir / f"{split}_input_ids.npy", mmap_mode="r")
        self.labels = np.load(data_dir / f"{split}_labels.npy", mmap_mode="r")
        if self.input_ids.shape != self.labels.shape:
            raise ValueError(f"{split} input_ids 和 labels shape 不一致")
        self.seq_len = int(self.input_ids.shape[1])

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.from_numpy(np.asarray(self.input_ids[idx], dtype=np.int64)),
            "labels": torch.from_numpy(np.asarray(self.labels[idx], dtype=np.int64)),
        }


def config_from_dict(data: dict) -> RDTConfig:
    valid = {field.name for field in fields(RDTConfig)}
    cfg = RDTConfig(**{key: value for key, value in data.items() if key in valid})
    cfg.validate()
    return cfg


def resolve_checkpoint(path: str | Path) -> Path:
    path = Path(path)
    if path.is_file() and path.name == "latest.json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return path.parent.parent / data["checkpoint"]
    if path.is_dir() and (path / "latest.json").exists():
        data = json.loads((path / "latest.json").read_text(encoding="utf-8"))
        return path.parent / data["checkpoint"]
    if path.is_dir() and (path / "checkpoints" / "latest.json").exists():
        latest = path / "checkpoints" / "latest.json"
        data = json.loads(latest.read_text(encoding="utf-8"))
        return path / data["checkpoint"]
    return path


def load_pretrained(path: str | Path) -> tuple[RDTConfig, dict]:
    ckpt = resolve_checkpoint(path)
    if ckpt.is_dir():
        cfg = config_from_dict(json.loads((ckpt / "config.json").read_text(encoding="utf-8")))
        state = torch.load(ckpt / "pytorch_model.bin", map_location="cpu", weights_only=False)
        return cfg, state
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = config_from_dict(payload["config"])
    return cfg, payload["model"]


def load_sft_checkpoint(
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    path: Path,
    device: torch.device,
) -> tuple[int, int]:
    trainer_state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    if "samples_seen" not in trainer_state:
        raise ValueError("SFT resume requires an SFT checkpoint")
    optimizer.load_state_dict(trainer_state["optimizer"])
    if trainer_state.get("scaler"):
        scaler.load_state_dict(trainer_state["scaler"])
    if "rng_cpu" in trainer_state:
        torch.random.set_rng_state(trainer_state["rng_cpu"])
    if device.type == "cuda" and trainer_state.get("rng_cuda"):
        torch.cuda.set_rng_state_all(trainer_state["rng_cuda"])
    return int(trainer_state.get("step", -1)) + 1, int(trainer_state.get("samples_seen", 0))


def cosine_lr(step: int, total_steps: int, lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


class EpochSampler:
    """Infinite shuffled epochs. Cursor counts consumed samples, excluding loader lookahead."""

    def __init__(self, size, seed, offset):
        self.size, self.seed, self.offset = size, seed, offset

    def __iter__(self):
        epoch, start = divmod(self.offset, self.size)
        while True:
            rng = torch.Generator().manual_seed(self.seed + epoch)
            yield from torch.randperm(self.size, generator=rng).tolist()[start:]
            epoch += 1
            start = 0


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    recurrence_steps: int,
    val_steps: int,
    logit_chunk_size: int,
    use_fp8_linears: bool,
) -> float:
    was_training = model.training
    model.eval()
    total = torch.zeros((), device=device)
    count = 0
    for batch in itertools.islice(loader, val_steps):
        valid = int((batch["labels"] != IGNORE_INDEX).sum())
        count += valid
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=amp_dtype)
            if device.type == "cuda" and amp_dtype != torch.float32
            else nullcontext()
        )
        with autocast_ctx, transformer_engine_fp8_context(use_fp8_linears):
            out = model(
                input_ids,
                labels,
                recurrence_steps=recurrence_steps,
                return_logits=False,
                logit_chunk_size=logit_chunk_size,
            )
        total += out["main_loss"].float() * valid
    model.train(was_training)
    if not count:
        raise ValueError("验证集没有有效标签")
    return total.item() / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_data_dir", default="data/sft_18k")
    parser.add_argument("--checkpoint", default="runs/dense_rdt_120m/checkpoints/latest.json")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--resume_latest", action="store_true")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--out_dir", default="runs/dense_rdt_120m_sft")
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--rdt_depth", type=int, default=4)
    parser.add_argument("--epochs", type=float, default=3.0)        # 2.0→3.0：overtrained checkpoint 需要更多 SFT
    parser.add_argument("--total_steps", type=int, default=0)
    parser.add_argument("--micro_batch_size", type=int, default=6)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-5)     # 2e-5→3e-5：对齐预训练结束 LR
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)        # 0.2→0.1：允许更大 LR 衰减范围
    parser.add_argument("--warmup_steps", type=int, default=200)        # 100→200：更平缓的预热
    parser.add_argument("--weight_decay", type=float, default=0.01)       # 0.05→0.01：SFT 保留更多预训练知识
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--num_workers", type=int, default=15)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--val_every", type=int, default=100)
    parser.add_argument("--val_steps", type=int, default=20)         # 8→20：降低 val_loss 方差
    parser.add_argument("--save_every", type=int, default=200)        # 500→200：频繁保存以便挑选最佳 checkpoint
    parser.add_argument("--keep_last", type=int, default=3)
    parser.add_argument("--logit_chunk_size", type=int, default=8192)
    parser.add_argument("--use_fp8_linears", dest="use_fp8_linears", action="store_true", default=True)
    parser.add_argument("--disable_fp8_linears", dest="use_fp8_linears", action="store_false")
    parser.add_argument("--use_flash_attn", dest="use_flash_attn", action="store_true", default=True)
    parser.add_argument("--disable_flash_attn", dest="use_flash_attn", action="store_false")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile_mode", choices=["default", "reduce-overhead", "max-autotune"], default="default")
    parser.add_argument("--compile_cudagraphs", dest="compile_cudagraphs", action="store_true", default=False)
    parser.add_argument("--disable_compile_cudagraphs", dest="compile_cudagraphs", action="store_false")
    parser.add_argument("--peak_tflops", type=float, default=419.0)
    parser.add_argument("--sync_checkpoint", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--cpu_smoke", action="store_true", help="小模型 CPU 回归测试，需指定 total_steps 和 out_dir")
    args = parser.parse_args()
    if min(args.micro_batch_size, args.grad_accum_steps, args.log_every, args.val_every,
           args.val_steps, args.keep_last, args.epochs) <= 0 or args.grad_clip < 0 or args.num_workers < 0 or args.total_steps < 0:
        parser.error("SFT batch/累积步数/日志周期/验证步数/保存数量/epochs 必须为正，grad_clip 和 num_workers 不能为负")
    if args.cpu_smoke:
        if args.total_steps <= 0 or args.out_dir == "runs/dense_rdt_120m_sft":
            parser.error("CPU smoke 请显式指定 --total_steps 和独立的 --out_dir")
        args.dtype, args.use_fp8_linears, args.compile = "fp32", False, False
        args.peak_tflops = 0

    torch.manual_seed(args.seed)
    enable_tf32()
    configure_cuda_defaults()
    torch.set_num_threads(max(1, args.num_workers))

    device = torch.device("cuda" if not args.cpu_smoke and torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.cpu_smoke:
        raise RuntimeError("SFT 训练需要 CUDA")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持 BF16，请改用 --dtype fp16")
    if args.use_fp8_linears and not te_fp8_available():
        print("警告：当前环境不支持 Transformer Engine FP8，已关闭 FP8 Linear", flush=True)
        args.use_fp8_linears = False

    train_set = SFTNumpyDataset(args.sft_data_dir, "train")
    val_set = SFTNumpyDataset(args.sft_data_dir, "val")
    if args.seq_len != train_set.seq_len:
        raise ValueError(f"--seq_len={args.seq_len} 与 SFT 数据 seq_len={train_set.seq_len} 不一致")
    if not len(train_set) or not len(val_set) or val_set.seq_len != args.seq_len:
        raise ValueError("训练集和验证集不能为空且序列长度必须一致")
    steps_per_epoch = len(train_set) / (args.micro_batch_size * args.grad_accum_steps)
    total_steps = args.total_steps or math.ceil(steps_per_epoch * args.epochs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = resume_checkpoint(out_dir, args.resume, args.resume_latest)
    source = resume_path or args.checkpoint
    cfg, state = load_pretrained(source)
    if not args.cpu_smoke and args.tokenizer is None:
        args.tokenizer = "tokenizer.json"
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    cfg.use_fp8_linears = bool(args.use_fp8_linears)
    cfg.use_flash_attn = bool(args.use_flash_attn)
    cfg.gradient_checkpointing = args.gradient_checkpointing
    model = RDTLanguageModel(cfg).to(device)
    load_weights(model, state)
    del state
    if amp_dtype != torch.float32:
        model.set_rope_dtype(amp_dtype)

    optimizer = build_adamw(
        build_weight_decay_param_groups(model, args.weight_decay),
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(args.dtype == "fp16"))
    start_step = samples_seen = 0
    if resume_path is not None:
        start_step, samples_seen = load_sft_checkpoint(optimizer, scaler, resume_path, device)
        print(f"已从 SFT checkpoint 恢复：{resume_path}，继续 step={start_step}, samples_seen={samples_seen:,}", flush=True)

    if start_step >= total_steps:
        print("SFT 已完成，无需更新")
        return
    train_loader = DataLoader(
        train_set, batch_size=args.micro_batch_size,
        sampler=EpochSampler(len(train_set), args.seed, samples_seen),
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        prefetch_factor=4 if args.num_workers else None,
    )
    val_loader = DataLoader(
        val_set, batch_size=args.micro_batch_size, shuffle=False,
        generator=torch.Generator().manual_seed(args.seed + 1),
        num_workers=min(args.num_workers, 4), pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    compile_enabled = False
    if args.compile:
        if importlib.util.find_spec("triton") is None:
            print("警告：未找到 Triton，跳过 torch.compile", flush=True)
        else:
            if not args.compile_cudagraphs:
                import torch._inductor.config as inductor_config

                inductor_config.triton.cudagraphs = False
            model = torch.compile(model, mode=args.compile_mode)
            compile_enabled = True
            print(f"torch.compile：已启用 mode={args.compile_mode}, cudagraphs={args.compile_cudagraphs}", flush=True)

    print_environment_health(
        dtype=args.dtype,
        compile_enabled=compile_enabled,
        compile_mode=args.compile_mode,
        gradient_checkpointing=cfg.gradient_checkpointing,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        rdt_depth=args.rdt_depth,
        fixed_shape=True,
    )
    with torch.random.fork_rng():
        attention_status = attention_sanity_check(amp_dtype if amp_dtype != torch.float32 else torch.bfloat16)
    if cfg.use_flash_attn and HAS_FLASH_ATTN2 and not attention_status.get("flash_attn2_ok", False):
        unwrap_model(model).set_use_flash_attn(False)
        cfg.use_flash_attn = False
        print("警告：FlashAttention2 sanity 失败，已降级到 SDPA", flush=True)

    print(f"SFT 数据：train={len(train_set):,} val={len(val_set):,} seq_len={args.seq_len}", flush=True)
    print(f"checkpoint={resolve_checkpoint(source)}", flush=True)
    print(f"参数量={count_parameters(unwrap_model(model)):,} attention={attention_backend_name(cfg.use_flash_attn)} fp8={cfg.use_fp8_linears}", flush=True)

    train_iter = iter(train_loader)
    model.train()
    logged_samples = 0
    rolling_loss = torch.zeros((), device=device)
    rolling_count = 0
    last_time = time.perf_counter()
    last_saved_step = final_step = start_step - 1
    writer = CheckpointWriter(args.sync_checkpoint)
    updating = False

    def save(reason):
        nonlocal last_saved_step
        if last_saved_step == final_step or updating:
            return
        writer.save(out_dir, model, optimizer, scaler, final_step, cfg, args.keep_last,
                    args.tokenizer, reason, samples_seen=samples_seen)
        last_saved_step = final_step

    try:
        overflow_retries = 0
        while final_step + 1 < total_steps:
            step = final_step + 1
            writer.check()
            lr = cosine_lr(step, total_steps, args.lr, args.warmup_steps, args.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device)

            # 先收集每个 micro-batch 的有效 token 数，用于按 token 数加权梯度。
            # 避免"assistant 内容短的 batch"和"内容长的 batch"获得相同梯度权重。
            if not overflow_retries:
                batches = [next(train_iter) for _ in range(args.grad_accum_steps)]
            valid_counts = [int((b["labels"] != IGNORE_INDEX).sum()) for b in batches]
            total_valid_tokens = sum(valid_counts)
            if not total_valid_tokens:
                raise ValueError("整个累积步都没有有效标签")
            for batch, n_valid in zip(batches, valid_counts):
                if not n_valid:
                    continue
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                autocast_ctx = (
                    torch.autocast(device_type="cuda", dtype=amp_dtype)
                    if amp_dtype != torch.float32
                    else nullcontext()
                )
                with autocast_ctx, transformer_engine_fp8_context(cfg.use_fp8_linears):
                    out = model(
                        input_ids,
                        labels,
                        recurrence_steps=args.rdt_depth,
                        return_logits=False,
                        logit_chunk_size=args.logit_chunk_size,
                    )
                    raw_loss = out["main_loss"]
                    # 按该 micro-batch 有效 token 占比加权，等价于对全部 token 取平均
                    loss = raw_loss * (n_valid / total_valid_tokens)
                scaler.scale(loss).backward()
                step_loss = step_loss + loss.detach().float()

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip or float("inf"))
            norm, loss_value = torch.stack((grad_norm.float(), step_loss)).tolist()
            if not math.isfinite(norm) or not math.isfinite(loss_value):
                optimizer.zero_grad(set_to_none=True)
                overflow_retries += 1
                if not scaler.is_enabled() or not math.isfinite(loss_value) or overflow_retries > 16:
                    raise FloatingPointError(f"step={step} loss={loss_value} grad_norm={norm}")
                scaler.update()
                print(f"FP16 overflow: retry step={step} ({overflow_retries}/16)", flush=True)
                continue
            overflow_retries = 0
            updating = True
            scaler.step(optimizer)
            scaler.update()

            samples_seen += args.grad_accum_steps * args.micro_batch_size
            logged_samples += args.grad_accum_steps * args.micro_batch_size
            final_step = step
            updating = False
            rolling_loss += step_loss
            rolling_count += 1
            if step % args.log_every == 0 or step % args.val_every == 0:
                if device.type == "cuda":
                    torch.cuda.current_stream().synchronize()
                now = time.perf_counter()
                dt = max(1e-6, now - last_time)
                samples_s = logged_samples / dt
                avg_loss = float((rolling_loss / max(1, rolling_count)).item())
                val_text = ""
                if step % args.val_every == 0:
                    val_loss = validate(
                        model,
                        val_loader,
                        device=device,
                        amp_dtype=amp_dtype,
                        recurrence_steps=args.rdt_depth,
                        val_steps=args.val_steps,
                        logit_chunk_size=args.logit_chunk_size,
                        use_fp8_linears=cfg.use_fp8_linears,
                    )
                    val_text = f" val_loss={val_loss:.4f} val_ppl={safe_ppl(val_loss):.2f}"
                    last_time = time.perf_counter()
                else:
                    last_time = now
                tokens_s = samples_s * args.seq_len
                mfu_text = ""
                if device.type == "cuda":
                    peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
                    mfu_text = f" peak_alloc={peak_gib:.2f}GiB"
                if args.peak_tflops > 0:
                    flops = estimated_train_flops_per_token(cfg, args.rdt_depth, args.seq_len) * tokens_s
                    mfu_text += f" mfu={flops / (args.peak_tflops * 1e12) * 100:.2f}%"
                eta = (total_steps - step - 1) * dt / rolling_count / 3600.0
                print(
                    f"step={step} loss={avg_loss:.4f} ppl={safe_ppl(avg_loss):.2f}{val_text} "
                    f"lr={lr:.2e} grad_norm={norm:.3f} samples_seen={samples_seen:,} "
                    f"samples/s={samples_s:.1f} tok/s={tokens_s:.0f} eta={eta:.2f}h{mfu_text}",
                    flush=True,
                )
                rolling_loss.zero_()
                rolling_count = 0
                logged_samples = 0

            if args.save_every > 0 and step > 0 and step % args.save_every == 0:
                save("periodic")
        save("final")
    except BaseException as exc:
        save(f"exception:{type(exc).__name__}")
        raise
    finally:
        writer.close()


if __name__ == "__main__":
    main()
