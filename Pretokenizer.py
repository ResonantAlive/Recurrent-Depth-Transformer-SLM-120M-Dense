"""
文件作用：把 jsonl 文本数据预分词为训练用 tokens.bin。
默认会从每个源 jsonl 文件随机抽取验证样本，分别写入 data/train_tokens 和 data/val_tokens。
train.py 只读取预分词后的 tokens.bin，不在训练时做 tokenizer 编码。
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
from array import array
from pathlib import Path

import numpy as np
from tqdm import tqdm

from rdt_slm.tokenizer_utils import TokenizerAdapter

_WORKER_TOKENIZER: TokenizerAdapter | None = None
_WORKER_APPEND_EOS = False
_WORKER_EOS_ID: int | None = None


def init_tokenizer_worker(tokenizer_path: str, append_eos: bool) -> None:
    global _WORKER_TOKENIZER, _WORKER_APPEND_EOS, _WORKER_EOS_ID
    _WORKER_TOKENIZER = TokenizerAdapter(tokenizer_path)
    _WORKER_APPEND_EOS = bool(append_eos)
    _WORKER_EOS_ID = _WORKER_TOKENIZER.eos_id


def encode_worker(item: tuple[int, str, bool]) -> tuple[bool, list[int]]:
    if _WORKER_TOKENIZER is None:
        raise RuntimeError("tokenizer worker is not initialized")
    _, text, is_val = item
    ids = _WORKER_TOKENIZER.encode(text, add_special_tokens=False)
    if _WORKER_APPEND_EOS:
        if _WORKER_EOS_ID is None:
            raise RuntimeError("tokenizer has no EOS id")
        ids.append(_WORKER_EOS_ID)
    return is_val, ids


def iter_bounded_encoded(
    executor: concurrent.futures.Executor,
    items,
    *,
    max_pending: int,
):
    pending: set[concurrent.futures.Future] = set()
    for item in items:
        pending.add(executor.submit(encode_worker, item))
        if len(pending) >= max(1, max_pending):
            done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                yield future.result()
    while pending:
        done, pending = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
        for future in done:
            yield future.result()


def iter_jsonl_text(path: Path, text_key: str):
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if text_key not in obj:
                raise KeyError(f"{path}:{line_no} missing key {text_key!r}")
            text = obj[text_key]
            if not isinstance(text, str):
                raise TypeError(f"{path}:{line_no} key {text_key!r} must be str")
            yield line_no, text


def choose_val_lines(path: Path, text_key: str, val_fraction: float, min_docs: int, seed: int) -> tuple[set[int], int]:
    digest = hashlib.blake2b(str(path.resolve()).encode("utf-8"), digest_size=8).digest()
    path_seed = int.from_bytes(digest, "little") & 0xFFFFFFFF
    rng = random.Random(seed ^ path_seed)
    selected: set[int] = set()
    reservoir: list[int] = []
    doc_count = 0
    for line_no, _ in iter_jsonl_text(path, text_key):
        doc_count += 1
        if val_fraction > 0.0 and rng.random() < val_fraction:
            selected.add(line_no)
        if len(reservoir) < max(1, min_docs):
            reservoir.append(line_no)
        else:
            j = rng.randint(0, doc_count - 1)
            if j < len(reservoir):
                reservoir[j] = line_no
    if doc_count == 0:
        raise ValueError(f"{path} 没有可用文本")
    required = min(min_docs, doc_count)
    for line_no in reservoir:
        if len(selected) >= required:
            break
        selected.add(line_no)
    return selected, doc_count


def write_meta(
    out_dir: Path,
    *,
    dtype: str,
    tokenizer: str,
    vocab_size: int,
    text_key: str,
    append_eos: bool,
    split: str,
    documents: int,
    tokens: int,
    files: list[str],
    docs_by_file: dict[str, int],
    val_fraction: float,
) -> None:
    meta = {
        "dtype": dtype,
        "tokenizer": str(Path(tokenizer).resolve()),
        "vocab_size": vocab_size,
        "text_key": text_key,
        "append_eos": bool(append_eos),
        "split": split,
        "documents": documents,
        "tokens": tokens,
        "files": files,
        "documents_by_file": docs_by_file,
        "val_fraction": val_fraction,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, nargs="+", help="jsonl file(s)")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output_dir", default="data/train_tokens")
    parser.add_argument("--val_output_dir", default="data/val_tokens")
    parser.add_argument("--text_key", default="text")
    parser.add_argument("--append_eos", action="store_true")
    parser.add_argument("--dtype", choices=["uint16", "uint32"], default="uint16")
    parser.add_argument("--val_fraction", type=float, default=0.001)
    parser.add_argument("--val_min_docs_per_file", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--worker_queue_size", type=int, default=60)
    args = parser.parse_args()

    if args.workers < 1:
        raise ValueError("--workers 必须 >= 1")
    if args.worker_queue_size < args.workers:
        raise ValueError("--worker_queue_size 必须 >= --workers")
    if args.val_fraction < 0.0 or args.val_fraction >= 1.0:
        raise ValueError("--val_fraction 必须在 [0, 1) 范围内")
    if args.val_min_docs_per_file < 1:
        raise ValueError("--val_min_docs_per_file 必须 >= 1")

    tok = TokenizerAdapter(args.tokenizer)
    dtype_info = np.iinfo(np.dtype(args.dtype))
    if tok.vocab_size - 1 > dtype_info.max:
        raise ValueError(f"vocab_size={tok.vocab_size} does not fit {args.dtype}")
    eos_id = tok.eos_id
    if args.append_eos and eos_id is None:
        raise ValueError("tokenizer has no detectable eos id; omit --append_eos or add EOS to tokenizer")

    input_paths = [Path(name) for name in args.input]
    val_lines_by_file: dict[Path, set[int]] = {}
    total_docs_by_file: dict[str, int] = {}
    print("第一遍扫描：为每个源文件抽取验证集行号", flush=True)
    for path in input_paths:
        selected, doc_count = choose_val_lines(path, args.text_key, args.val_fraction, args.val_min_docs_per_file, args.seed)
        val_lines_by_file[path] = selected
        total_docs_by_file[str(path.resolve())] = doc_count
        print(f"  {path}：文档={doc_count}，验证文档={len(selected)}", flush=True)

    train_dir = Path(args.output_dir)
    val_dir = Path(args.val_output_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    train_bin = train_dir / "tokens.bin"
    val_bin = val_dir / "tokens.bin"
    typecode = "H" if args.dtype == "uint16" else "I"

    train_docs = 0
    train_tokens = 0
    val_docs = 0
    val_tokens = 0
    train_docs_by_file: dict[str, int] = {}
    val_docs_by_file: dict[str, int] = {}

    print(f"第二遍扫描：写入 train/val tokens.bin，workers={args.workers}", flush=True)
    with train_bin.open("wb") as train_out, val_bin.open("wb") as val_out:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=init_tokenizer_worker,
            initargs=(args.tokenizer, args.append_eos),
        ) as executor:
            for path in input_paths:
                resolved = str(path.resolve())
                train_docs_by_file[resolved] = 0
                val_docs_by_file[resolved] = 0
                selected = val_lines_by_file[path]

                def items_for_file():
                    for line_no, text in iter_jsonl_text(path, args.text_key):
                        yield line_no, text, line_no in selected

                encoded_iter = iter_bounded_encoded(
                    executor,
                    items_for_file(),
                    max_pending=args.worker_queue_size,
                )
                total_for_progress = total_docs_by_file.get(resolved, 0)
                for is_val, ids in tqdm(encoded_iter, desc=f"tokenizing {path.name}", total=total_for_progress):
                    if not ids:
                        continue
                    if is_val:
                        array(typecode, ids).tofile(val_out)
                        val_tokens += len(ids)
                        val_docs += 1
                        val_docs_by_file[resolved] += 1
                    else:
                        array(typecode, ids).tofile(train_out)
                        train_tokens += len(ids)
                        train_docs += 1
                        train_docs_by_file[resolved] += 1

    if train_tokens == 0:
        raise ValueError("训练 tokens 为 0，请降低 val_fraction 或检查输入数据")
    if val_tokens == 0:
        raise ValueError("验证 tokens 为 0，请提高 val_fraction 或检查输入数据")
    missing_val = [file for file, count in val_docs_by_file.items() if count < args.val_min_docs_per_file]
    if missing_val:
        raise ValueError(f"以下文件没有足够验证样本：{missing_val}")

    files = [str(p.resolve()) for p in input_paths]
    write_meta(
        train_dir,
        dtype=args.dtype,
        tokenizer=args.tokenizer,
        vocab_size=tok.vocab_size,
        text_key=args.text_key,
        append_eos=args.append_eos,
        split="train",
        documents=train_docs,
        tokens=train_tokens,
        files=files,
        docs_by_file=train_docs_by_file,
        val_fraction=args.val_fraction,
    )
    write_meta(
        val_dir,
        dtype=args.dtype,
        tokenizer=args.tokenizer,
        vocab_size=tok.vocab_size,
        text_key=args.text_key,
        append_eos=args.append_eos,
        split="val",
        documents=val_docs,
        tokens=val_tokens,
        files=files,
        docs_by_file=val_docs_by_file,
        val_fraction=args.val_fraction,
    )
    summary = {
        "train_dir": str(train_dir.resolve()),
        "val_dir": str(val_dir.resolve()),
        "train_documents": train_docs,
        "train_tokens": train_tokens,
        "val_documents": val_docs,
        "val_tokens": val_tokens,
        "source_documents_by_file": total_docs_by_file,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
