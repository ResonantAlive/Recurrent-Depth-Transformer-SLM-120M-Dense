"""
文件作用：从预训练 checkpoint 初始化 120M Dense-RDT 模型，并在 PrepareSFT.py 生成的 ChatML 数据上做全参 SFT。
训练输出保存为 Hugging Face 仓库风格 checkpoint，默认独立写入 runs/dense_rdt_120m_sft，避免覆盖预训练主线。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import time
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from rdt_slm.config import RDTConfig
from rdt_slm.env_check import attention_sanity_check, print_environment_health
from rdt_slm.model import (
    HAS_FLASH_ATTN2,
    HAS_TRANSFORMER_ENGINE,
    RDTLanguageModel,
    attention_backend_name,
    count_parameters,
    transformer_engine_fp8_context,
)
from train import (
    build_adamw,
    build_weight_decay_param_groups,
    configure_cuda_defaults,
    copy_tokenizer_to_checkpoint,
    enable_tf32,
    estimated_train_flops_per_token,
    safe_ppl,
    unwrap_model,
    write_hf_config,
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


def latest_sft_checkpoint(out_dir: Path) -> Path | None:
    latest_json = out_dir / "checkpoints" / "latest.json"
    if latest_json.exists():
        data = json.loads(latest_json.read_text(encoding="utf-8"))
        path = out_dir / data["checkpoint"]
        if path.exists():
            return path
    ckpt_dir = out_dir / "checkpoints"
    if not ckpt_dir.exists():
        return None
    checkpoints = sorted(p for p in ckpt_dir.iterdir() if p.name.startswith("step_"))
    return checkpoints[-1] if checkpoints else None


def load_sft_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    path: Path,
    device: torch.device,
) -> tuple[int, int]:
    state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=False)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        print(f"警告：SFT resume missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}", flush=True)
    trainer_state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(trainer_state["optimizer"])
    if "scaler" in trainer_state:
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


def cycle_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def save_sft_checkpoint(
    out_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    cfg: RDTConfig,
    tokenizer_path: str | None,
    keep_last: int,
    samples_seen: int,
    reason: str,
) -> Path:
    raw_model = unwrap_model(model)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    write_hf_config(out_dir / "config.json", cfg)
    name = f"step_{step:07d}"
    final_dir = ckpt_dir / name
    tmp_dir = ckpt_dir / f".{name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    write_hf_config(tmp_dir / "config.json", cfg)
    (tmp_dir / "generation_config.json").write_text(
        json.dumps({"max_length": cfg.max_seq_len, "do_sample": True, "temperature": 0.7, "top_k": 40}, indent=2),
        encoding="utf-8",
    )
    torch.save(raw_model.state_dict(), tmp_dir / "pytorch_model.bin")
    torch.save(
        {
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": int(step),
            "samples_seen": int(samples_seen),
            "reason": reason,
            "rng_cpu": torch.random.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        tmp_dir / "trainer_state.pt",
    )
    copy_tokenizer_to_checkpoint(tokenizer_path, tmp_dir)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(tmp_dir, final_dir)
    latest = {"checkpoint": f"checkpoints/{name}", "step": int(step), "samples_seen": int(samples_seen)}
    latest_tmp = ckpt_dir / "latest.json.tmp"
    latest_tmp.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    os.replace(latest_tmp, ckpt_dir / "latest.json")
    old = sorted(p for p in ckpt_dir.iterdir() if p.name.startswith("step_"))[:-keep_last]
    for path in old:
        shutil.rmtree(path)
    return final_dir


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader_iter,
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
    total = 0.0
    for _ in range(max(1, val_steps)):
        batch = next(loader_iter)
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
        total += float(out["main_loss"].detach().float().item())
    if was_training:
        model.train()
    return total / max(1, val_steps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft_data_dir", default="data/sft_18k")
    parser.add_argument("--checkpoint", default="runs/dense_rdt_120m/checkpoints/latest.json")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--resume_latest", action="store_true")
    parser.add_argument("--tokenizer", default="tokenizer.json")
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
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    enable_tf32()
    configure_cuda_defaults()
    torch.set_num_threads(max(1, args.num_workers))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("SFT 训练需要 CUDA")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持 BF16，请改用 --dtype fp16")
    if args.use_fp8_linears and not HAS_TRANSFORMER_ENGINE:
        print("警告：未检测到 Transformer Engine，已关闭 FP8 Linear", flush=True)
        args.use_fp8_linears = False

    train_set = SFTNumpyDataset(args.sft_data_dir, "train")
    val_set = SFTNumpyDataset(args.sft_data_dir, "val")
    if args.seq_len != train_set.seq_len:
        raise ValueError(f"--seq_len={args.seq_len} 与 SFT 数据 seq_len={train_set.seq_len} 不一致")
    train_loader = DataLoader(
        train_set,
        batch_size=args.micro_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.micro_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=max(1, min(args.num_workers, 4)),
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    steps_per_epoch = max(1, len(train_loader) // max(1, args.grad_accum_steps))
    total_steps = args.total_steps if args.total_steps > 0 else max(1, int(math.ceil(steps_per_epoch * args.epochs)))

    cfg, state = load_pretrained(args.checkpoint)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    cfg.use_fp8_linears = bool(args.use_fp8_linears)
    cfg.use_flash_attn = bool(args.use_flash_attn)
    cfg.gradient_checkpointing = False
    model = RDTLanguageModel(cfg).to(device)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        print(f"警告：load_state_dict missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}", flush=True)
    if amp_dtype != torch.float32:
        model.set_rope_dtype(amp_dtype)

    optimizer = build_adamw(
        build_weight_decay_param_groups(model, args.weight_decay),
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=device,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(args.dtype == "fp16"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_step = 0
    samples_seen = 0
    resume_path = Path(args.resume) if args.resume else None
    if args.resume_latest and resume_path is None:
        resume_path = latest_sft_checkpoint(out_dir)
    if resume_path is not None:
        start_step, samples_seen = load_sft_checkpoint(model, optimizer, scaler, resume_path, device)
        print(f"已从 SFT checkpoint 恢复：{resume_path}，继续 step={start_step}, samples_seen={samples_seen:,}", flush=True)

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
        gradient_checkpointing=False,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        rdt_depth=args.rdt_depth,
        fixed_shape=True,
    )
    attention_status = attention_sanity_check(amp_dtype if amp_dtype != torch.float32 else torch.bfloat16)
    if cfg.use_flash_attn and HAS_FLASH_ATTN2 and not attention_status.get("flash_attn2_ok", False):
        unwrap_model(model).set_use_flash_attn(False)
        cfg.use_flash_attn = False
        print("警告：FlashAttention2 sanity 失败，已降级到 SDPA", flush=True)

    print(f"SFT 数据：train={len(train_set):,} val={len(val_set):,} seq_len={args.seq_len}", flush=True)
    print(f"checkpoint={resolve_checkpoint(args.checkpoint)}", flush=True)
    print(f"参数量={count_parameters(unwrap_model(model)):,} attention={attention_backend_name(cfg.use_flash_attn)} fp8={cfg.use_fp8_linears}", flush=True)

    train_iter = cycle_loader(train_loader)
    val_iter = cycle_loader(val_loader)
    model.train()
    logged_samples = 0
    rolling_loss = torch.zeros((), device=device)
    rolling_count = 0
    last_time = time.perf_counter()
    last_saved_step = -1

    try:
        for step in range(start_step, total_steps):
            lr = cosine_lr(step, total_steps, args.lr, args.warmup_steps, args.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            step_loss = torch.zeros((), device=device)

            # 先收集每个 micro-batch 的有效 token 数，用于按 token 数加权梯度。
            # 避免"assistant 内容短的 batch"和"内容长的 batch"获得相同梯度权重。
            micro_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
            micro_valid_tokens: list[int] = []
            for _ in range(args.grad_accum_steps):
                batch = next(train_iter)
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                n_valid = int((labels != IGNORE_INDEX).sum().item())
                micro_inputs.append((input_ids, labels))
                micro_valid_tokens.append(max(1, n_valid))
            total_valid_tokens = max(1, sum(micro_valid_tokens))

            for (input_ids, labels), n_valid in zip(micro_inputs, micro_valid_tokens):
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
                samples_seen += int(input_ids.size(0))
                logged_samples += int(input_ids.size(0))

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if not torch.isfinite(grad_norm).item():
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
                print(f"警告：step={step} grad_norm 非有限，跳过 optimizer step", flush=True)
                continue
            scaler.step(optimizer)
            scaler.update()

            rolling_loss += step_loss
            rolling_count += 1
            if step % args.log_every == 0:
                now = time.perf_counter()
                dt = max(1e-6, now - last_time)
                samples_s = logged_samples / dt
                avg_loss = float((rolling_loss / max(1, rolling_count)).item())
                val_text = ""
                if step % args.val_every == 0:
                    val_loss = validate(
                        model,
                        val_iter,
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
                if args.peak_tflops > 0:
                    flops = estimated_train_flops_per_token(cfg, args.rdt_depth, args.seq_len) * tokens_s
                    mfu_text = f" mfu={flops / (args.peak_tflops * 1e12) * 100:.2f}%"
                eta = (total_steps - step - 1) / max(1e-6, (1.0 / max(1e-6, dt / max(1, args.log_every)))) / 3600.0
                print(
                    f"step={step} loss={avg_loss:.4f} ppl={safe_ppl(avg_loss):.2f}{val_text} "
                    f"lr={lr:.2e} grad_norm={float(grad_norm):.3f} samples_seen={samples_seen:,} "
                    f"samples/s={samples_s:.1f} eta={eta:.2f}h{mfu_text}",
                    flush=True,
                )
                rolling_loss.zero_()
                rolling_count = 0
                logged_samples = 0

            if args.save_every > 0 and step > 0 and step % args.save_every == 0:
                path = save_sft_checkpoint(out_dir, model, optimizer, scaler, step, cfg, args.tokenizer, args.keep_last, samples_seen, "periodic")
                print(f"已保存 SFT checkpoint：{path}", flush=True)
                last_saved_step = step
    except KeyboardInterrupt:
        path = save_sft_checkpoint(out_dir, model, optimizer, scaler, max(0, step), cfg, args.tokenizer, args.keep_last, samples_seen, "keyboard_interrupt")
        print(f"收到中断，已保存 SFT checkpoint：{path}", flush=True)
        return

    final_step = total_steps - 1
    if last_saved_step != final_step:
        path = save_sft_checkpoint(out_dir, model, optimizer, scaler, final_step, cfg, args.tokenizer, args.keep_last, samples_seen, "final")
    else:
        path = out_dir / "checkpoints" / f"step_{final_step:07d}"
    print(f"SFT 结束，最终 checkpoint：{path}", flush=True)


if __name__ == "__main__":
    main()
