"""
文件作用：专门做 1 个 epoch 的自我认知 SFT 校准。
脚本会生成 RDT-Solmen-120M 自我认知 anchor 数据，混入 850 条普通 SFT 样本，然后调用 PrepareSFT.py 和 train_sft.py 训练。
默认用于服务器：从当前 SFT checkpoint 继续校准，输出到 runs/dense_rdt_120m_sft_myself。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from PrepareSFT import conversations_to_messages, history_to_pairs, is_valid_sample, normalize_text


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_SFT = Path(os.environ.get("SFT_RAW_DIR", "/root/autodl-tmp/deepctrl-sft-data/sft_data_zh.jsonl"))
DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "PRETRAIN_CKPT",
        str(PROJECT_DIR / "runs/dense_rdt_120m_sft/checkpoints/latest.json"),
    )
)


def iter_jsonl_paths(path: Path) -> list[Path]:
    if path.is_dir():
        paths = sorted(path.rglob("*.jsonl"))
    elif path.is_file():
        paths = [path]
    else:
        raise FileNotFoundError(str(path))
    if not paths:
        raise FileNotFoundError(f"没有找到 jsonl：{path}")
    return paths


def sample_has_minimind(obj: dict[str, Any]) -> bool:
    parts: list[str] = []
    for role, content in conversations_to_messages(obj.get("conversations")):
        parts.append(role)
        parts.append(content)
    for key in ("instruction", "input", "output", "data_source"):
        parts.append(normalize_text(obj.get(key)))
    for user, assistant in history_to_pairs(obj.get("history")):
        parts.append(user)
        parts.append(assistant)
    return "minimind" in "\n".join(parts).lower()


def collect_ordinary_samples(input_path: Path, count: int) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    seen = 0
    skipped = 0
    for path in iter_jsonl_paths(input_path):
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(samples) >= count:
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
                if not isinstance(obj, dict) or not is_valid_sample(obj) or sample_has_minimind(obj):
                    skipped += 1
                    continue
                samples.append(obj)
        if len(samples) >= count:
            break
    if len(samples) < count:
        raise RuntimeError(f"普通 SFT 样本不足：需要 {count}，实际 {len(samples)}，seen={seen} skipped={skipped}")
    print(f"普通 SFT：读取 {seen} 行，跳过 {skipped} 行，保留 {len(samples)} 条", flush=True)
    return samples


def run(cmd: list[str]) -> None:
    print("执行命令：", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_DIR, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_sft", default=str(DEFAULT_BASE_SFT))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--tokenizer", default=str(PROJECT_DIR / "tokenizer.json"))
    parser.add_argument("--ordinary_samples", type=int, default=850)
    parser.add_argument("--identity_repeat", type=int, default=25)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--rdt_depth", type=int, default=4)
    parser.add_argument("--micro_batch_size", type=int, default=6)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--warmup_steps", type=int, default=20)
    parser.add_argument("--num_workers", type=int, default=15)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--out_dir", default=str(PROJECT_DIR / "runs/dense_rdt_120m_sft_myself"))
    parser.add_argument("--data_dir", default=str(PROJECT_DIR / "data/sft_myself"))
    parser.add_argument("--work_jsonl", default=str(PROJECT_DIR / "dataset/myself_mixed.jsonl"))
    parser.add_argument("--anchor_jsonl", default=str(PROJECT_DIR / "dataset/rdt_solmen_identity_anchor.jsonl"))
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--use_fp8_linears", action="store_true")
    args = parser.parse_args()

    base_sft = Path(args.base_sft)
    checkpoint = Path(args.checkpoint)
    tokenizer = Path(args.tokenizer)
    if not base_sft.exists():
        raise FileNotFoundError(str(base_sft))
    if not checkpoint.exists():
        raise FileNotFoundError(str(checkpoint))
    if not tokenizer.exists():
        raise FileNotFoundError(str(tokenizer))

    anchor_jsonl = Path(args.anchor_jsonl)
    work_jsonl = Path(args.work_jsonl)
    data_dir = Path(args.data_dir)
    anchor_jsonl.parent.mkdir(parents=True, exist_ok=True)
    work_jsonl.parent.mkdir(parents=True, exist_ok=True)

    run(
        [
            sys.executable,
            str(PROJECT_DIR / "MakeIdentityAnchor.py"),
            "--output",
            str(anchor_jsonl),
            "--repeat",
            str(args.identity_repeat),
        ]
    )

    ordinary = collect_ordinary_samples(base_sft, args.ordinary_samples)
    anchor_lines = [line for line in anchor_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    with work_jsonl.open("w", encoding="utf-8") as f:
        for line in anchor_lines:
            f.write(line + "\n")
        for obj in ordinary:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"混合数据：identity={len(anchor_lines)} ordinary={len(ordinary)} total={len(anchor_lines) + len(ordinary)} -> {work_jsonl}", flush=True)

    if data_dir.exists():
        import shutil

        shutil.rmtree(data_dir)
    prepare_cmd = [
        sys.executable,
        str(PROJECT_DIR / "PrepareSFT.py"),
        "--input",
        str(work_jsonl),
        "--tokenizer",
        str(tokenizer),
        "--output_dir",
        str(data_dir),
        "--sample_size",
        str(len(anchor_lines) + len(ordinary)),
        "--sample_mode",
        "first",
        "--max_seq_len",
        str(args.seq_len),
        "--val_fraction",
        "0.05",
        "--disable_brand_filter",
    ]
    run(prepare_cmd)

    train_cmd = [
        sys.executable,
        str(PROJECT_DIR / "train_sft.py"),
        "--sft_data_dir",
        str(data_dir),
        "--checkpoint",
        str(checkpoint),
        "--tokenizer",
        str(tokenizer),
        "--out_dir",
        str(args.out_dir),
        "--seq_len",
        str(args.seq_len),
        "--rdt_depth",
        str(args.rdt_depth),
        "--epochs",
        "1",
        "--micro_batch_size",
        str(args.micro_batch_size),
        "--grad_accum_steps",
        str(args.grad_accum_steps),
        "--lr",
        str(args.lr),
        "--warmup_steps",
        str(args.warmup_steps),
        "--min_lr_ratio",
        "0.2",
        "--weight_decay",
        "0.0",
        "--grad_clip",
        "1.0",
        "--dtype",
        args.dtype,
        "--disable_fp8_linears",
        "--num_workers",
        str(args.num_workers),
        "--log_every",
        "5",
        "--val_every",
        "25",
        "--val_steps",
        "4",
        "--save_every",
        "50",
        "--keep_last",
        "3",
    ]
    if args.use_fp8_linears:
        train_cmd.remove("--disable_fp8_linears")
        train_cmd.append("--use_fp8_linears")
    if args.compile:
        train_cmd.extend(["--compile", "--compile_mode", "default", "--disable_compile_cudagraphs"])
    run(train_cmd)


if __name__ == "__main__":
    main()
