"""
文件作用：保存 120M Dense-RDT 模型的全部结构超参数。
这里不放训练步数、学习率、数据路径；这些由 train.py 管理。
小白只需要知道：改模型尺寸、层数、专家数、上下文长度时优先改这里或 train.py 的命令行参数。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class RDTConfig:
    vocab_size: int = 53376
    max_seq_len: int = 2048
    d_model: int = 1024
    n_layers: int = 6
    n_heads: int = 16
    n_kv_heads: int = 4
    rope_base: float = 500000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    ffn_hidden_size: int = 2816
    tie_embeddings: bool = True
    gradient_checkpointing: bool = False
    residual_scale_by_recurrence: bool = True
    residual_branch_init: float = 1.0
    input_injection_init: float = 0.10
    init_std: float = 0.02
    use_flash_attn: bool = True
    # 这里的 FP8 指 NVIDIA Transformer Engine 真实 FP8 路线；没有 TE 时训练脚本会自动降级为 BF16/FP16 Linear。
    use_fp8_linears: bool = True
    # 默认关闭 MTP head 才能保持约 120M 参数；开启后会额外增加 vocab_size*d_model 参数。
    use_mtp_head: bool = False

    def validate(self) -> None:
        if self.vocab_size < 1:
            raise ValueError("vocab_size 必须为正数")
        if self.d_model < 1:
            raise ValueError("d_model 必须为正数")
        if self.n_layers < 1:
            raise ValueError("n_layers 必须为正数")
        if self.n_heads < 1 or self.n_kv_heads < 1:
            raise ValueError("n_heads 和 n_kv_heads 必须为正数")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model 必须能被 n_heads 整除")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads 必须能被 n_kv_heads 整除")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("RoPE 需要偶数 head_dim，请调整 d_model 或 n_heads")
        if self.ffn_hidden_size < 1:
            raise ValueError("ffn_hidden_size 必须为正数")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout 必须在 [0, 1) 范围内")
        if self.max_seq_len < 1:
            raise ValueError("max_seq_len 必须为正数")
        if self.init_std <= 0:
            raise ValueError("init_std 必须为正数")
        if not 0.0 < self.residual_branch_init < 2.0:
            raise ValueError("residual_branch_init 必须在 (0, 2) 范围内")

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "RDTConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls(**data)
        cfg.validate()
        return cfg
