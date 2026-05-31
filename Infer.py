"""
文件作用：加载训练保存的 Dense-RDT checkpoint，并用固定 depth=4 做快速推理测试。
默认读取 runs/dense_rdt_120m/checkpoints/latest.json，默认使用当前目录 tokenizer.json。
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path

import torch
import torch.nn.functional as F

from rdt_slm.config import RDTConfig
from rdt_slm.model import HAS_TRANSFORMER_ENGINE, RDTLanguageModel, attention_backend_name, transformer_engine_fp8_context
from rdt_slm.tokenizer_utils import TokenizerAdapter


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


def load_model_checkpoint(path: Path) -> tuple[RDTConfig, dict]:
    path = resolve_checkpoint(path)
    if path.is_dir():
        cfg = config_from_dict(json.loads((path / "config.json").read_text(encoding="utf-8")))
        state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=False)
        return cfg, state
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    return cfg, ckpt["model"]


def choose_tokenizer(checkpoint: Path, tokenizer_arg: str | None) -> Path:
    if tokenizer_arg:
        return Path(tokenizer_arg)
    checkpoint = resolve_checkpoint(checkpoint)
    if checkpoint.is_dir() and (checkpoint / "tokenizer.json").exists():
        return checkpoint / "tokenizer.json"
    local = Path("tokenizer.json")
    if local.exists():
        return local
    raise FileNotFoundError("找不到 tokenizer.json，请用 --tokenizer 指定")


@torch.no_grad()
def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / max(temperature, 1e-6)
    if top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def pad_for_fp8_linear(input_ids: torch.Tensor, pad_id: int, enabled: bool) -> tuple[torch.Tensor, int]:
    if not enabled:
        return input_ids, 0
    batch = input_ids.size(0)
    seq_len = input_ids.size(1)
    pad_tokens = 0
    while (batch * (seq_len + pad_tokens)) % 8 != 0:
        pad_tokens += 1
    if pad_tokens == 0:
        return input_ids, 0
    pad = input_ids.new_full((input_ids.size(0), pad_tokens), int(pad_id))
    return torch.cat([input_ids, pad], dim=1), pad_tokens


@torch.no_grad()
def generate_text(
    model: RDTLanguageModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    recurrence_steps: int,
    temperature: float,
    top_k: int,
    amp_dtype: torch.dtype,
    use_fp8_linears: bool,
    pad_id: int,
    stop_token_ids: tuple[int, ...] = (),
) -> torch.Tensor:
    model.eval()
    stop_set = set(int(x) for x in stop_token_ids)
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if input_ids.is_cuda and amp_dtype != torch.float32
        else nullcontext()
    )
    with autocast_ctx:
        for _ in range(max_new_tokens):
            raw_idx = input_ids[:, -model.cfg.max_seq_len :]
            actual_len = raw_idx.size(1)
            idx = raw_idx
            idx, pad_tokens = pad_for_fp8_linear(idx, pad_id, use_fp8_linears and idx.is_cuda)
            with transformer_engine_fp8_context(use_fp8_linears):
                logits_all = model(idx, recurrence_steps=recurrence_steps)["logits"]
                logits = logits_all[:, actual_len - 1, :]
            next_id = sample_next_token(logits.float(), temperature, top_k)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            if stop_set and all(int(x) in stop_set for x in next_id.view(-1).detach().cpu().tolist()):
                break
    return input_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="runs/dense_rdt_120m/checkpoints/latest.json")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--prompt", default="你好，简单介绍一下你自己。")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--recurrence_steps", "--depth", dest="recurrence_steps", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--disable_fp8_linears", action="store_true")
    parser.add_argument("--disable_flash_attn", action="store_true")
    args = parser.parse_args()

    checkpoint = resolve_checkpoint(args.checkpoint)
    tokenizer_path = choose_tokenizer(checkpoint, args.tokenizer)
    tok = TokenizerAdapter(str(tokenizer_path))

    cfg, state = load_model_checkpoint(checkpoint)
    if args.disable_fp8_linears or not HAS_TRANSFORMER_ENGINE:
        cfg.use_fp8_linears = False
    if args.disable_flash_attn:
        cfg.use_flash_attn = False
    cfg.gradient_checkpointing = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device.type == "cuda" and args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 CUDA 设备不支持 BF16，请改用 --dtype fp16 或 fp32")

    model = RDTLanguageModel(cfg).to(device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"警告：load_state_dict missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        if missing:
            print(f"  missing 示例：{missing[:5]}", flush=True)
        if unexpected:
            print(f"  unexpected 示例：{unexpected[:5]}", flush=True)
    if device.type == "cuda" and amp_dtype != torch.float32:
        model.set_rope_dtype(amp_dtype)

    ids = torch.tensor([tok.encode(args.prompt, add_special_tokens=False)], dtype=torch.long, device=device)
    pad_id = tok.pad_id if tok.pad_id is not None else (tok.eos_id if tok.eos_id is not None else 0)
    stop_ids = set()
    im_end_id = tok._token_to_id("<|im_end|>") if hasattr(tok, "_token_to_id") else None
    if im_end_id is not None:
        stop_ids.add(int(im_end_id))
    if tok.eos_id is not None:
        stop_ids.add(int(tok.eos_id))
    print(f"checkpoint={checkpoint}", flush=True)
    print(f"tokenizer={tokenizer_path}", flush=True)
    print(f"device={device} dtype={args.dtype} depth={args.recurrence_steps}", flush=True)
    print(f"attention={attention_backend_name(cfg.use_flash_attn)} fp8_linear={cfg.use_fp8_linears}", flush=True)

    with torch.inference_mode():
        out = generate_text(
            model,
            ids,
            max_new_tokens=args.max_new_tokens,
            recurrence_steps=args.recurrence_steps,
            temperature=args.temperature,
            top_k=args.top_k,
            amp_dtype=amp_dtype,
            use_fp8_linears=cfg.use_fp8_linears,
            pad_id=pad_id,
            stop_token_ids=tuple(sorted(stop_ids)),
        )
    print("\n===== 输出 =====")
    output_ids = out[0].detach().cpu().tolist()
    while output_ids and output_ids[-1] in stop_ids:
        output_ids = output_ids[:-1]
    print(tok.decode(output_ids))


if __name__ == "__main__":
    main()
