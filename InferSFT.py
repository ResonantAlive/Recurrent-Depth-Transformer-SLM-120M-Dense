"""
文件作用：加载 SFT 后的 Dense-RDT checkpoint，并按训练时相同的 ChatML 模板做指令推理。
默认优先读取 D:/RDT-120M/dense_rdt_120m_sft/checkpoints/latest.json；如果不存在，则读取 runs/dense_rdt_120m_sft/checkpoints/latest.json。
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


DEFAULT_SYSTEM = "你是一个有帮助、诚实、清晰的AI助手。"
DEFAULT_D_CHECKPOINT = Path("D:/RDT-120M/dense_rdt_120m_sft/checkpoints/latest.json")
DEFAULT_LOCAL_CHECKPOINT = Path("runs/dense_rdt_120m_sft/checkpoints/latest.json")


def default_checkpoint() -> str:
    if DEFAULT_D_CHECKPOINT.exists():
        return str(DEFAULT_D_CHECKPOINT)
    return str(DEFAULT_LOCAL_CHECKPOINT)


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


def parse_history(history_json: str | None) -> list[tuple[str, str]]:
    if not history_json:
        return []
    data = json.loads(history_json)
    if not isinstance(data, list):
        raise ValueError("--history_json 必须是 list")
    pairs: list[tuple[str, str]] = []
    for item in data:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            pairs.append((str(item[0]), str(item[1])))
        elif isinstance(item, dict):
            user = item.get("user") or item.get("input") or item.get("human")
            assistant = item.get("assistant") or item.get("output") or item.get("gpt")
            if user is not None and assistant is not None:
                pairs.append((str(user), str(assistant)))
    return pairs


def build_chatml_prompt(system: str, user: str, history: list[tuple[str, str]]) -> str:
    parts = [f"<|im_start|>system\n{system.strip()}\n<|im_end|>\n"]
    for old_user, old_assistant in history:
        parts.append(f"<|im_start|>user\n{old_user.strip()}\n<|im_end|>\n")
        parts.append(f"<|im_start|>assistant\n{old_assistant.strip()}\n<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{user.strip()}\n<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def extract_assistant_text(full_text: str) -> str:
    marker = "<|im_start|>assistant\n"
    if marker in full_text:
        text = full_text.rsplit(marker, 1)[-1]
    else:
        text = full_text
    end = text.find("<|im_end|>")
    if end >= 0:
        text = text[:end]
    return text.strip()


@torch.no_grad()
def sample_next_token(logits: torch.Tensor, temperature: float, top_k: int, top_p: float, repetition_penalty: float, recent_ids: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    if repetition_penalty != 1.0 and recent_ids.numel() > 0:
        unique = torch.unique(recent_ids)
        selected = logits[:, unique]
        selected = torch.where(selected < 0, selected * repetition_penalty, selected / repetition_penalty)
        logits[:, unique] = selected
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / max(temperature, 1e-6)
    if top_k > 0:
        values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        remove = cumulative > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_indices, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def pad_for_fp8_linear(input_ids: torch.Tensor, pad_id: int, enabled: bool) -> torch.Tensor:
    if not enabled:
        return input_ids
    batch = input_ids.size(0)
    seq_len = input_ids.size(1)
    pad_tokens = 0
    while (batch * (seq_len + pad_tokens)) % 8 != 0:
        pad_tokens += 1
    if pad_tokens == 0:
        return input_ids
    pad = input_ids.new_full((input_ids.size(0), pad_tokens), int(pad_id))
    return torch.cat([input_ids, pad], dim=1)


def tail_matches(input_ids: torch.Tensor, stop_ids: list[int]) -> bool:
    if not stop_ids or input_ids.size(1) < len(stop_ids):
        return False
    tail = input_ids[0, -len(stop_ids) :].detach().cpu().tolist()
    return tail == stop_ids


@torch.no_grad()
def generate(
    model: RDTLanguageModel,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    recurrence_steps: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
    repetition_window: int,
    amp_dtype: torch.dtype,
    use_fp8_linears: bool,
    pad_id: int,
    stop_ids: list[int],
    eos_id: int | None,
) -> torch.Tensor:
    model.eval()
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=amp_dtype)
        if input_ids.is_cuda and amp_dtype != torch.float32
        else nullcontext()
    )
    with autocast_ctx:
        for _ in range(max_new_tokens):
            raw_idx = input_ids[:, -model.cfg.max_seq_len :]
            actual_len = raw_idx.size(1)
            idx = pad_for_fp8_linear(raw_idx, pad_id, use_fp8_linears and raw_idx.is_cuda)
            with transformer_engine_fp8_context(use_fp8_linears):
                logits_all = model(idx, recurrence_steps=recurrence_steps)["logits"]
                logits = logits_all[:, actual_len - 1, :]
            recent = input_ids[:, -max(1, repetition_window) :]
            next_id = sample_next_token(logits, temperature, top_k, top_p, repetition_penalty, recent)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            if eos_id is not None and int(next_id.item()) == int(eos_id):
                break
            if tail_matches(input_ids, stop_ids):
                break
    return input_ids


def load_model(args: argparse.Namespace, checkpoint: Path) -> tuple[RDTLanguageModel, RDTConfig, torch.device, torch.dtype]:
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
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        print(f"警告：load_state_dict missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}", flush=True)
        if result.missing_keys:
            print(f"  missing 示例：{result.missing_keys[:5]}", flush=True)
        if result.unexpected_keys:
            print(f"  unexpected 示例：{result.unexpected_keys[:5]}", flush=True)
    if device.type == "cuda" and amp_dtype != torch.float32:
        model.set_rope_dtype(amp_dtype)
    return model, cfg, device, amp_dtype


def run_once(args: argparse.Namespace, model: RDTLanguageModel, cfg: RDTConfig, tok: TokenizerAdapter, device: torch.device, amp_dtype: torch.dtype, user_text: str, history: list[tuple[str, str]]) -> str:
    prompt = build_chatml_prompt(args.system, user_text, history)
    ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)], dtype=torch.long, device=device)
    prompt_len = ids.size(1)
    pad_id = tok.pad_id if tok.pad_id is not None else (tok.eos_id if tok.eos_id is not None else 0)
    stop_ids = tok.encode("<|im_end|>", add_special_tokens=False)
    out = generate(
        model,
        ids,
        max_new_tokens=args.max_new_tokens,
        recurrence_steps=args.recurrence_steps,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
        amp_dtype=amp_dtype,
        use_fp8_linears=cfg.use_fp8_linears,
        pad_id=pad_id,
        stop_ids=stop_ids,
        eos_id=tok.eos_id,
    )
    new_ids = out[0, prompt_len:].detach().cpu().tolist()
    if stop_ids and len(new_ids) >= len(stop_ids):
        for i in range(0, len(new_ids) - len(stop_ids) + 1):
            if new_ids[i : i + len(stop_ids)] == stop_ids:
                new_ids = new_ids[:i]
                break
    return extract_assistant_text(tok.decode(new_ids))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=default_checkpoint())
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--prompt", default="请介绍一下你自己。")
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--history_json", default=None, help='历史对话，例如 [["你好","你好，有什么可以帮你？"]]')
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--recurrence_steps", "--depth", dest="recurrence_steps", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.08)
    parser.add_argument("--repetition_window", type=int, default=256)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--disable_fp8_linears", action="store_true")
    parser.add_argument("--disable_flash_attn", action="store_true")
    args = parser.parse_args()

    checkpoint = resolve_checkpoint(args.checkpoint)
    tokenizer_path = choose_tokenizer(checkpoint, args.tokenizer)
    tok = TokenizerAdapter(str(tokenizer_path))
    model, cfg, device, amp_dtype = load_model(args, checkpoint)

    print(f"checkpoint={checkpoint}", flush=True)
    print(f"tokenizer={tokenizer_path}", flush=True)
    print(f"device={device} dtype={args.dtype} depth={args.recurrence_steps}", flush=True)
    print(f"attention={attention_backend_name(cfg.use_flash_attn)} fp8_linear={cfg.use_fp8_linears}", flush=True)

    history = parse_history(args.history_json)
    if args.interactive:
        print("进入交互模式。输入 exit 或 quit 退出。", flush=True)
        while True:
            user_text = input("\n用户> ").strip()
            if user_text.lower() in {"exit", "quit"}:
                break
            if not user_text:
                continue
            answer = run_once(args, model, cfg, tok, device, amp_dtype, user_text, history)
            print(f"\n助手> {answer}", flush=True)
            history.append((user_text, answer))
    else:
        answer = run_once(args, model, cfg, tok, device, amp_dtype, args.prompt, history)
        print("\n===== 输出 =====")
        print(answer)


if __name__ == "__main__":
    main()
