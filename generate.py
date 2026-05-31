"""
文件作用：读取 checkpoint 做生成测试。默认按 SFT 训练使用的 ChatML 模板包装 prompt，并在 <|im_end|> 或 <|endoftext|> 停止。
如果要测试纯预训练续写，可传入 --raw_prompt 关闭 ChatML 包装。
"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path

import torch

from rdt_slm.config import RDTConfig
from rdt_slm.model import RDTLanguageModel, transformer_engine_fp8_context
from rdt_slm.tokenizer_utils import TokenizerAdapter


DEFAULT_SYSTEM = "你是一个有帮助、诚实、清晰的AI助手。"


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


def build_chatml_prompt(system: str, user: str) -> str:
    return (
        f"<|im_start|>system\n{system.strip()}\n<|im_end|>\n"
        f"<|im_start|>user\n{user.strip()}\n<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def trim_stop_tokens(ids: list[int], stop_ids: set[int]) -> list[int]:
    while ids and ids[-1] in stop_ids:
        ids = ids[:-1]
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--raw_prompt", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--recurrence_steps", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--disable_fp8_linears", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    if device.type == "cuda" and args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 CUDA 设备不支持 BF16，请改用 --dtype fp16 或 fp32")

    tok = TokenizerAdapter(args.tokenizer)
    cfg, state = load_model_checkpoint(Path(args.checkpoint))
    if args.disable_fp8_linears:
        cfg.use_fp8_linears = False

    model = RDTLanguageModel(cfg).to(device)
    if device.type == "cuda" and amp_dtype != torch.float32:
        model.set_rope_dtype(amp_dtype)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        print(f"警告：load_state_dict missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}", flush=True)

    prompt = args.prompt if args.raw_prompt else build_chatml_prompt(args.system, args.prompt)
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    stop_ids = set()
    im_end_id = tok._token_to_id("<|im_end|>") if hasattr(tok, "_token_to_id") else None
    if im_end_id is not None:
        stop_ids.add(int(im_end_id))
    if tok.eos_id is not None:
        stop_ids.add(int(tok.eos_id))

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if device.type == "cuda" and amp_dtype != torch.float32
        else nullcontext()
    )
    with torch.no_grad(), autocast_ctx, transformer_engine_fp8_context(cfg.use_fp8_linears):
        out = model.generate(
            ids,
            args.max_new_tokens,
            args.recurrence_steps,
            args.temperature,
            args.top_k,
            stop_token_ids=tuple(sorted(stop_ids)),
        )

    out_ids = out[0].detach().cpu().tolist()
    if args.raw_prompt:
        print(tok.decode(trim_stop_tokens(out_ids, stop_ids)))
    else:
        new_ids = trim_stop_tokens(out_ids[len(prompt_ids) :], stop_ids)
        print(tok.decode(new_ids).strip())


if __name__ == "__main__":
    main()
