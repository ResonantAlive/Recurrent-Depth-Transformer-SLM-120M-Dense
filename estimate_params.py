"""
文件作用：估算 120M Dense-RDT 配置的总参数量和主要参数来源。
它不训练模型，只用于确认当前超参数是否接近目标参数量。
"""

from __future__ import annotations

import argparse

from rdt_slm.config import RDTConfig
from rdt_slm.model import RDTLanguageModel, count_parameters


def estimate_dense_transformer_params(cfg: RDTConfig) -> int:
    embed = cfg.vocab_size * cfg.d_model
    head_dim = cfg.d_model // cfg.n_heads
    attn = (
        cfg.d_model * cfg.n_heads * head_dim
        + cfg.d_model * cfg.n_kv_heads * head_dim
        + cfg.d_model * cfg.n_kv_heads * head_dim
        + cfg.n_heads * head_dim * cfg.d_model
    )
    dense_ffn = 3 * cfg.d_model * cfg.ffn_hidden_size
    norms = 2 * cfg.d_model
    transformer = cfg.n_layers * (attn + dense_ffn + norms)
    output = 0 if cfg.tie_embeddings else cfg.vocab_size * cfg.d_model
    final_norm = cfg.d_model
    recurrent_gates = 2 * cfg.d_model
    residual_gates = 2 * cfg.n_layers
    mtp_head = cfg.vocab_size * cfg.d_model if cfg.use_mtp_head else 0
    return embed + transformer + output + mtp_head + final_norm + recurrent_gates + residual_gates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffn_hidden_size", "--ffn_dim", "--expert_hidden_size", dest="ffn_hidden_size", type=int, default=2816)
    parser.add_argument("--d_model", type=int, default=1024)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--vocab_size", type=int, default=53376)
    parser.add_argument("--enable_mtp_head", action="store_true", help="开启独立 MTP head，会额外增加 vocab_size*d_model 参数")
    args = parser.parse_args()

    cfg = RDTConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        ffn_hidden_size=args.ffn_hidden_size,
        use_mtp_head=args.enable_mtp_head,
    )
    model = RDTLanguageModel(cfg)
    total = count_parameters(model)
    estimated = estimate_dense_transformer_params(cfg)
    print(f"total_params={total:,}")
    print(f"estimated_params={estimated:,}")
    print(f"embedding_params={cfg.vocab_size * cfg.d_model:,}")
    print(f"mtp_head_params={(cfg.vocab_size * cfg.d_model if cfg.use_mtp_head else 0):,}")
    print(f"dense_ffn_hidden={cfg.ffn_hidden_size:,}")
    print(f"use_mtp_head={cfg.use_mtp_head}")


if __name__ == "__main__":
    main()
