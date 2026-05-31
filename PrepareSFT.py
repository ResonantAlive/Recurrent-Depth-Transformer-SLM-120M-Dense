"""
文件作用：从原始 SFT JSONL 数据集中抽样，转换为 ChatML，并预分词成固定长度 SFT 训练数据。
默认只在 assistant 输出部分计算 loss，system/user/history 部分 labels 会被置为 -100。
主数据集默认过滤 MiniMind 等品牌自我认知污染；append_input 追加数据不做该过滤，适合混入 RDT-Solmen 自我描述样本。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from rdt_slm.tokenizer_utils import TokenizerAdapter


DEFAULT_SYSTEM = "你是一个有帮助、诚实、清晰的AI助手。"
IGNORE_INDEX = -100
DEFAULT_BRAND_FILTER_TERMS = ["minimind"]


def iter_jsonl_paths(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.jsonl")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(str(path))
    if not paths:
        raise FileNotFoundError("没有找到 jsonl 文件")
    return paths


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def history_to_pairs(history: Any) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if not isinstance(history, list):
        return pairs
    pending_user: str | None = None
    for item in history:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            user = normalize_text(item[0])
            assistant = normalize_text(item[1])
            if user and assistant:
                pairs.append((user, assistant))
            continue
        if isinstance(item, dict):
            role = normalize_text(item.get("role")).lower()
            content = normalize_text(item.get("content"))
            if not content:
                continue
            if role in {"user", "human"}:
                pending_user = content
            elif role in {"assistant", "gpt", "bot"} and pending_user:
                pairs.append((pending_user, content))
                pending_user = None
    return pairs


def conversations_to_messages(conversations: Any) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = []
    if not isinstance(conversations, list):
        return messages
    for item in conversations:
        if not isinstance(item, dict):
            continue
        role = normalize_text(item.get("role")).lower()
        content = normalize_text(item.get("content"))
        if not content:
            continue
        if role in {"system", "user", "assistant"}:
            messages.append((role, content))
        elif role == "human":
            messages.append(("user", content))
        elif role in {"gpt", "bot"}:
            messages.append(("assistant", content))
    return messages


def is_valid_sample(obj: dict) -> bool:
    messages = conversations_to_messages(obj.get("conversations"))
    if messages:
        has_user = any(role == "user" for role, _ in messages)
        has_assistant = any(role == "assistant" for role, _ in messages)
        return has_user and has_assistant
    user = normalize_text(obj.get("input"))
    output = normalize_text(obj.get("output"))
    history = history_to_pairs(obj.get("history"))
    return bool(output and (user or history))


def sample_text_for_filter(obj: dict) -> str:
    parts: list[str] = []
    for role, content in conversations_to_messages(obj.get("conversations")):
        parts.append(role)
        parts.append(content)
    for key in ("instruction", "input", "output", "language", "data_source"):
        parts.append(normalize_text(obj.get(key)))
    for user, assistant in history_to_pairs(obj.get("history")):
        parts.append(user)
        parts.append(assistant)
    return "\n".join(part for part in parts if part)


def is_brand_contaminated(obj: dict, reject_terms: list[str]) -> bool:
    if not reject_terms:
        return False
    text = sample_text_for_filter(obj).lower()
    return any(term.lower() in text for term in reject_terms if term.strip())


def reservoir_sample(
    paths: list[Path],
    sample_size: int,
    seed: int,
    reject_terms: list[str] | None = None,
    sample_mode: str = "reservoir",
) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    sample: list[dict] = []
    seen = 0
    valid = 0
    skipped = 0
    brand_filtered = 0
    by_language: dict[str, int] = {}
    by_source: dict[str, int] = {}
    reject_terms = reject_terms or []

    for path in paths:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in tqdm(f, desc=f"读取 {path.name}", dynamic_ncols=True):
                if sample_mode == "first" and len(sample) >= sample_size:
                    break
                seen += 1
                line = line.strip()
                if not line:
                    skipped += 1
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if not is_valid_sample(obj):
                    skipped += 1
                    continue
                if is_brand_contaminated(obj, reject_terms):
                    skipped += 1
                    brand_filtered += 1
                    continue

                valid += 1
                lang = normalize_text(obj.get("language")) or "unknown"
                source = normalize_text(obj.get("data_source")) or "unknown"
                by_language[lang] = by_language.get(lang, 0) + 1
                by_source[source] = by_source.get(source, 0) + 1
                if len(sample) < sample_size:
                    sample.append(obj)
                elif sample_mode == "reservoir":
                    j = rng.randrange(valid)
                    if j < sample_size:
                        sample[j] = obj
        if sample_mode == "first" and len(sample) >= sample_size:
            break

    rng.shuffle(sample)
    stats = {
        "seen_lines": seen,
        "valid_samples": valid,
        "skipped": skipped,
        "brand_filtered": brand_filtered,
        "brand_filter_terms": reject_terms,
        "sampled": len(sample),
        "sample_mode": sample_mode,
        "sampling_stop_mode": "first_valid_until_sample_size" if sample_mode == "first" else "reservoir_full_scan",
        "language_counts_seen": by_language,
        "top_sources_seen": dict(sorted(by_source.items(), key=lambda kv: kv[1], reverse=True)[:20]),
    }
    return sample, stats


def load_all_valid_samples(paths: list[Path]) -> tuple[list[dict], dict]:
    samples: list[dict] = []
    seen = 0
    skipped = 0
    for path in paths:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in tqdm(f, desc=f"读取附加数据 {path.name}", dynamic_ncols=True):
                seen += 1
                line = line.strip()
                if not line:
                    skipped += 1
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if not is_valid_sample(obj):
                    skipped += 1
                    continue
                samples.append(obj)
    return samples, {"seen_lines": seen, "valid_samples": len(samples), "skipped": skipped}


def add_text(tok: TokenizerAdapter, ids: list[int], mask: list[bool], text: str, trainable: bool) -> None:
    part = tok.encode(text, add_special_tokens=False)
    ids.extend(part)
    mask.extend([trainable] * len(part))


def encode_chatml_sample(tok: TokenizerAdapter, obj: dict, max_seq_len: int) -> tuple[np.ndarray, np.ndarray] | None:
    ids: list[int] = []
    train_mask: list[bool] = []
    messages = conversations_to_messages(obj.get("conversations"))

    if messages:
        has_system = any(role == "system" for role, _ in messages)
        if not has_system:
            add_text(tok, ids, train_mask, f"<|im_start|>system\n{DEFAULT_SYSTEM}\n<|im_end|>\n", False)
        for role, content in messages:
            add_text(tok, ids, train_mask, f"<|im_start|>{role}\n", False)
            add_text(tok, ids, train_mask, f"{content}\n<|im_end|>\n", role == "assistant")
    else:
        system = normalize_text(obj.get("instruction")) or DEFAULT_SYSTEM
        user = normalize_text(obj.get("input"))
        output = normalize_text(obj.get("output"))
        if not output:
            return None
        add_text(tok, ids, train_mask, f"<|im_start|>system\n{system}\n<|im_end|>\n", False)
        for old_user, old_assistant in history_to_pairs(obj.get("history")):
            add_text(tok, ids, train_mask, f"<|im_start|>user\n{old_user}\n<|im_end|>\n", False)
            add_text(tok, ids, train_mask, "<|im_start|>assistant\n", False)
            add_text(tok, ids, train_mask, f"{old_assistant}\n<|im_end|>\n", True)
        if user:
            add_text(tok, ids, train_mask, f"<|im_start|>user\n{user}\n<|im_end|>\n", False)
        add_text(tok, ids, train_mask, "<|im_start|>assistant\n", False)
        add_text(tok, ids, train_mask, f"{output}\n<|im_end|>\n", True)

    if tok.eos_id is not None:
        ids.append(int(tok.eos_id))
        train_mask.append(True)
    if len(ids) < 2:
        return None

    max_full_len = max_seq_len + 1
    if len(ids) > max_full_len:
        ids = ids[:max_full_len]
        train_mask = train_mask[:max_full_len]

    pad_id = int(tok.pad_id if tok.pad_id is not None else (tok.eos_id or 0))
    input_ids = np.full((max_seq_len,), pad_id, dtype=np.int32)
    labels = np.full((max_seq_len,), IGNORE_INDEX, dtype=np.int32)
    seq_in = ids[:-1]
    seq_lab = ids[1:]
    seq_mask = train_mask[1:]
    if not any(seq_mask):
        return None

    length = min(max_seq_len, len(seq_in))
    input_ids[:length] = np.asarray(seq_in[:length], dtype=np.int32)
    lab = np.asarray(seq_lab[:length], dtype=np.int32)
    m = np.asarray(seq_mask[:length], dtype=bool)
    labels[:length][m] = lab[m]
    if np.all(labels == IGNORE_INDEX):
        return None
    return input_ids, labels


def write_preview(path: Path, samples: list[dict], limit: int = 20) -> None:
    with path.open("w", encoding="utf-8") as f:
        for obj in samples[:limit]:
            messages = conversations_to_messages(obj.get("conversations"))
            if messages:
                row = {
                    "format": "conversations",
                    "turns": len(messages),
                    "first_user": next((content[:500] for role, content in messages if role == "user"), ""),
                    "first_assistant": next((content[:500] for role, content in messages if role == "assistant"), ""),
                }
            else:
                row = {
                    "format": "input_output_history",
                    "id": obj.get("id"),
                    "language": obj.get("language"),
                    "instruction": normalize_text(obj.get("instruction"))[:200],
                    "input": normalize_text(obj.get("input"))[:500],
                    "output": normalize_text(obj.get("output"))[:500],
                    "history_turns": len(history_to_pairs(obj.get("history"))),
                    "data_source": obj.get("data_source"),
                }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--english_input", nargs="*", default=None)
    parser.add_argument("--english_fraction", type=float, default=0.2)
    parser.add_argument("--append_input", nargs="*", default=None)
    parser.add_argument("--append_repeat", type=int, default=1)
    parser.add_argument("--disable_brand_filter", action="store_true")
    parser.add_argument("--brand_filter_terms", nargs="*", default=DEFAULT_BRAND_FILTER_TERMS)
    parser.add_argument("--sample_mode", choices=["reservoir", "first"], default="reservoir")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output_dir", default="data/sft_18k")
    parser.add_argument("--sample_size", type=int, default=18000)
    parser.add_argument("--val_fraction", type=float, default=0.05)
    parser.add_argument("--max_seq_len", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20240530)
    args = parser.parse_args()

    paths = iter_jsonl_paths(args.input)
    tok = TokenizerAdapter(args.tokenizer)
    reject_terms = [] if args.disable_brand_filter else [term for term in args.brand_filter_terms if term.strip()]

    if args.english_input:
        english_paths = iter_jsonl_paths(args.english_input)
        english_size = int(round(args.sample_size * max(0.0, min(1.0, args.english_fraction))))
        main_size = max(1, args.sample_size - english_size)
        main_samples, main_stats = reservoir_sample(paths, main_size, args.seed, reject_terms, args.sample_mode)
        english_samples, english_stats = reservoir_sample(english_paths, english_size, args.seed + 1009, reject_terms, args.sample_mode)
        samples = main_samples + english_samples
        random.Random(args.seed + 2003).shuffle(samples)
        stats = {
            "sampling_mode": "stratified_main_english",
            "main_stats": main_stats,
            "english_stats": english_stats,
            "sampled": len(samples),
            "main_sample_target": main_size,
            "english_sample_target": english_size,
            "english_fraction": args.english_fraction,
        }
    else:
        samples, stats = reservoir_sample(paths, args.sample_size, args.seed, reject_terms, args.sample_mode)
        stats["sampling_mode"] = f"single_pool_{args.sample_mode}"
    if not samples:
        raise RuntimeError("没有抽到可用 SFT 样本")

    append_samples: list[dict] = []
    append_stats = {}
    if args.append_input:
        append_paths = iter_jsonl_paths(args.append_input)
        append_samples, append_stats = load_all_valid_samples(append_paths)

    encoded: list[tuple[np.ndarray, np.ndarray]] = []
    dropped_after_tokenize = 0
    for obj in tqdm(samples, desc="ChatML 转换和预分词", dynamic_ncols=True):
        item = encode_chatml_sample(tok, obj, args.max_seq_len)
        if item is None:
            dropped_after_tokenize += 1
            continue
        encoded.append(item)
    if len(encoded) < 2:
        raise RuntimeError("预分词后可用样本少于 2 条")

    append_encoded: list[tuple[np.ndarray, np.ndarray]] = []
    append_dropped_after_tokenize = 0
    if append_samples:
        for obj in tqdm(append_samples, desc="附加数据 ChatML 转换和预分词", dynamic_ncols=True):
            item = encode_chatml_sample(tok, obj, args.max_seq_len)
            if item is None:
                append_dropped_after_tokenize += 1
                continue
            append_encoded.append(item)

    rng = random.Random(args.seed + 17)
    rng.shuffle(encoded)
    val_count = max(1, int(round(len(encoded) * args.val_fraction)))
    val = encoded[:val_count]
    train = encoded[val_count:]
    if append_encoded:
        repeat = max(1, int(args.append_repeat))
        train.extend(append_encoded * repeat)
        rng.shuffle(train)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train_input_ids.npy", np.stack([x for x, _ in train], axis=0))
    np.save(out_dir / "train_labels.npy", np.stack([y for _, y in train], axis=0))
    np.save(out_dir / "val_input_ids.npy", np.stack([x for x, _ in val], axis=0))
    np.save(out_dir / "val_labels.npy", np.stack([y for _, y in val], axis=0))
    write_preview(out_dir / "preview.jsonl", samples + append_samples)

    meta = {
        **stats,
        "tokenizer": str(args.tokenizer),
        "max_seq_len": args.max_seq_len,
        "sample_size_requested": args.sample_size,
        "encoded_samples": len(encoded),
        "dropped_after_tokenize": dropped_after_tokenize,
        "append_stats": append_stats,
        "append_repeat": max(1, int(args.append_repeat)),
        "append_encoded_samples": len(append_encoded),
        "append_train_samples_after_repeat": len(append_encoded) * max(1, int(args.append_repeat)),
        "append_dropped_after_tokenize": append_dropped_after_tokenize,
        "train_samples": len(train),
        "val_samples": len(val),
        "ignore_index": IGNORE_INDEX,
        "format": "chatml",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
