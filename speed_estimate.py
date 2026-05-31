"""
文件作用：按当前 120M Dense-RDT 结构估算训练 2B tokens 的 FLOPs、optimizer steps 和耗时。
它不训练模型，只给你根据实测 tok/s 或普通 Dense 基线耗时做时间预估。
"""

from __future__ import annotations

import argparse

from rdt_slm.config import RDTConfig
from train import estimated_train_flops_per_token


DEFAULT_STAGES = (
    ("A", 0.35, 512, 2),
    ("B", 0.15, 1024, 2),
    ("C", 0.20, 1024, 3),
    ("D", 0.05, 2048, 3),
    ("E", 0.25, 2048, 4),
)


def seconds_to_text(seconds: float) -> str:
    hours = seconds / 3600.0
    days = hours / 24.0
    if days >= 1.0:
        return f"{hours:.2f} 小时 / {days:.2f} 天"
    return f"{hours:.2f} 小时"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total_tokens", type=int, default=2_000_000_000)
    parser.add_argument("--target_tokens_per_step", type=int, default=262144)
    parser.add_argument("--tok_s", type=float, default=0.0, help="填入真实训练日志中的 tok/s 后估算耗时")
    parser.add_argument("--dense_hours", type=float, default=0.0, help="填入普通 depth=1 Dense 训练同样 tokens 的小时数，估算 RDT 同等吞吐下耗时")
    parser.add_argument("--peak_tflops", type=float, default=0.0, help="填入硬件训练峰值 TFLOPS 后按 MFU 估算")
    parser.add_argument("--mfu", nargs="*", type=float, default=[0.10, 0.15, 0.20, 0.23, 0.25])
    args = parser.parse_args()

    cfg = RDTConfig(max_seq_len=2048)
    dense_flops_2048 = estimated_train_flops_per_token(cfg, 1, 2048)
    total_frac = sum(stage[1] for stage in DEFAULT_STAGES)
    if abs(total_frac - 1.0) > 1e-6:
        raise RuntimeError(f"stage fractions must sum to 1.0, got {total_frac}")

    weighted = []
    for name, frac, seq_len, depth in DEFAULT_STAGES:
        flops = estimated_train_flops_per_token(cfg, depth, seq_len)
        weighted.append((name, frac, seq_len, depth, flops))

    avg_flops = sum(frac * flops for _, frac, _, _, flops in weighted)
    total_flops = avg_flops * args.total_tokens
    dense_total_flops = dense_flops_2048 * args.total_tokens
    rdt_to_dense_ratio = avg_flops / dense_flops_2048
    steps = args.total_tokens / args.target_tokens_per_step

    print(f"普通 depth=1 Dense(seq=2048) FLOPs/token={dense_flops_2048 / 1e9:.3f} GF")
    for name, frac, seq_len, depth, flops in weighted:
        stage_steps = args.total_tokens * frac / args.target_tokens_per_step
        print(
            f"Stage {name} seq={seq_len}, depth={depth}, 占比={frac:.0%}, "
            f"FLOPs/token={flops / 1e9:.3f} GF, steps≈{stage_steps:,.0f}"
        )
    print(f"加权平均 FLOPs/token={avg_flops / 1e9:.3f} GF")
    print(f"RDT 相对普通 Dense(seq=2048) 计算倍率≈{rdt_to_dense_ratio:.2f}x")
    print(f"总训练量={args.total_tokens:,} tokens")
    print(f"普通 Dense(seq=2048) 计算量={dense_total_flops / 1e18:.3f} EFLOPs")
    print(f"RDT 计算量={total_flops / 1e18:.3f} EFLOPs")
    print(f"optimizer steps≈{steps:,.0f}")

    if args.tok_s > 0:
        print(f"按 tok/s={args.tok_s:,.0f} 估算耗时：{seconds_to_text(args.total_tokens / args.tok_s)}")

    if args.dense_hours > 0:
        print(f"如果普通 Dense(seq=2048) 需要 {args.dense_hours:.2f} 小时，同等硬件效率下 RDT 约需要 {args.dense_hours * rdt_to_dense_ratio:.2f} 小时")

    if args.peak_tflops > 0:
        for mfu in args.mfu:
            achieved = args.peak_tflops * 1e12 * mfu
            print(f"按 peak={args.peak_tflops:.0f} TFLOPS、MFU={mfu * 100:.0f}%：{seconds_to_text(total_flops / achieved)}")


if __name__ == "__main__":
    main()
