"""
文件作用：定义 120M Dense-RDT 小语言模型的核心结构。
包含 GQA 注意力、RoPE、RMSNorm、Dense SwiGLU FFN、RDT 循环深度，以及可选的 NVIDIA Transformer Engine FP8 Linear 路线。
训练入口 train.py 会调用这里的 RDTLanguageModel。
"""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import RDTConfig

IGNORE_INDEX: int = -100  # 与 PrepareSFT.py / train_sft.py 保持一致

try:
    from flash_attn import flash_attn_func

    HAS_FLASH_ATTN2 = True
    FLASH_ATTN_IMPORT_ERROR: str | None = None
except Exception as exc:
    flash_attn_func = None
    HAS_FLASH_ATTN2 = False
    FLASH_ATTN_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe as te_recipe

    HAS_TRANSFORMER_ENGINE = True
    TRANSFORMER_ENGINE_IMPORT_ERROR: str | None = None
except Exception as exc:
    te = None
    te_recipe = None
    HAS_TRANSFORMER_ENGINE = False
    TRANSFORMER_ENGINE_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


def attention_backend_name(use_flash_attn: bool = True) -> str:
    return "flash-attn2" if use_flash_attn and HAS_FLASH_ATTN2 else "torch-sdpa"


def transformer_engine_fp8_context(enabled: bool):
    """Transformer Engine 的 HYBRID recipe 对应 FP8 forward E4M3、backward E5M2。"""
    if not enabled or not HAS_TRANSFORMER_ENGINE:
        return nullcontext()
    assert te is not None and te_recipe is not None
    fmt = getattr(te_recipe.Format, "HYBRID", None)
    try:
        recipe = te_recipe.DelayedScaling(fp8_format=fmt, amax_history_len=16, amax_compute_algo="max", reduce_amax=False)
    except TypeError:
        recipe = te_recipe.DelayedScaling(fp8_format=fmt)

    autocast_fn = getattr(te, "autocast", None)
    if autocast_fn is not None:
        try:
            return autocast_fn(enabled=True, recipe=recipe)
        except TypeError:
            return autocast_fn(enabled=True, fp8_recipe=recipe)

    fp8_autocast_fn = getattr(te, "fp8_autocast", None)
    if fp8_autocast_fn is not None:
        return fp8_autocast_fn(enabled=True, fp8_recipe=recipe)
    return nullcontext()


def te_fp8_available() -> bool:
    if not HAS_TRANSFORMER_ENGINE or not torch.cuda.is_available():
        return False
    check = getattr(te, "is_fp8_available", None)
    if check is None:
        try:
            from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
        except ImportError:
            return False
        check = FP8GlobalStateManager.is_fp8_available
    status = check()
    return bool(status[0] if isinstance(status, tuple) else status)


def make_linear(in_features: int, out_features: int, *, bias: bool, use_te: bool) -> nn.Module:
    if use_te and HAS_TRANSFORMER_ENGINE:
        assert te is not None
        return te.Linear(in_features, out_features, bias=bias)
    return nn.Linear(in_features, out_features, bias=bias)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(dtype=orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, base: float):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim 必须为偶数")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:seq_len].to(device=device, dtype=dtype), self.sin[:seq_len].to(device=device, dtype=dtype)

    def set_compute_dtype(self, dtype: torch.dtype) -> None:
        # RoPE cache 保持 FP32，forward 中只把当前 slice 转到计算 dtype，避免长上下文相位精度被永久降级。
        self.cos = self.cos.float()
        self.sin = self.sin.float()


def apply_rope_btnd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    return torch.stack((x_even * cos - x_odd * sin, x_even * sin + x_odd * cos), dim=-1).flatten(-2)


def residual_logit_from_scale(scale: float) -> float:
    scale = min(1.999, max(0.001, float(scale)))
    return math.log(scale / (2.0 - scale))


def bounded_residual_scale(logit: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (2.0 * torch.sigmoid(logit)).to(dtype=dtype)


class GQAAttention(nn.Module):
    def __init__(self, cfg: RDTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.groups = cfg.n_heads // cfg.n_kv_heads
        self.use_flash_attn = cfg.use_flash_attn
        self.q_size = cfg.n_heads * self.head_dim
        self.kv_size = cfg.n_kv_heads * self.head_dim
        use_te = cfg.use_fp8_linears and HAS_TRANSFORMER_ENGINE
        self.qkv_proj = make_linear(cfg.d_model, self.q_size + 2 * self.kv_size, bias=False, use_te=use_te)
        self.o_proj = make_linear(self.q_size, cfg.d_model, bias=False, use_te=use_te)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = torch.split(qkv, [self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(bsz, seq_len, self.n_heads, self.head_dim)
        k = k.view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = v.view(bsz, seq_len, self.n_kv_heads, self.head_dim)
        rope = (rope[0].to(dtype=q.dtype), rope[1].to(dtype=q.dtype))
        q = apply_rope_btnd(q, *rope)
        k = apply_rope_btnd(k, *rope)

        if self.use_flash_attn and HAS_FLASH_ATTN2 and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            out = flash_attn_func(q, k, v, dropout_p=self.dropout if self.training else 0.0, causal=True)
            return self.o_proj(out.reshape(bsz, seq_len, self.q_size))

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        try:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
                enable_gqa=self.n_heads != self.n_kv_heads,
            )
        except (TypeError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                raise
            if self.n_heads != self.n_kv_heads:
                k = k.repeat_interleave(self.groups, dim=1)
                v = v.repeat_interleave(self.groups, dim=1)
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.q_size)
        return self.o_proj(out)


class DenseSwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_size: int, use_te: bool):
        super().__init__()
        self.w13 = make_linear(d_model, hidden_size * 2, bias=False, use_te=use_te)
        self.w2 = make_linear(hidden_size, d_model, bias=False, use_te=use_te)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class RDTBlock(nn.Module):
    def __init__(self, cfg: RDTConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQAAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        use_te = cfg.use_fp8_linears and HAS_TRANSFORMER_ENGINE
        self.ffn = DenseSwiGLUFFN(cfg.d_model, cfg.ffn_hidden_size, use_te)
        gate_init = residual_logit_from_scale(cfg.residual_branch_init)
        self.attn_residual_logit = nn.Parameter(torch.tensor(gate_init, dtype=torch.float32))
        self.ffn_residual_logit = nn.Parameter(torch.tensor(gate_init, dtype=torch.float32))

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], residual_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        attn_scale = residual_scale * bounded_residual_scale(self.attn_residual_logit, x.dtype)
        ffn_scale = residual_scale * bounded_residual_scale(self.ffn_residual_logit, x.dtype)
        x = x + self.attn(self.attn_norm(x), rope) * attn_scale
        ffn_out = self.ffn(self.ffn_norm(x))
        x = x + ffn_out * ffn_scale
        return x, x.new_zeros(())


class RDTLanguageModel(nn.Module):
    def __init__(self, cfg: RDTConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([RDTBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        self.mtp_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False) if cfg.use_mtp_head else None
        self.rotary = RotaryEmbedding(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_base)
        self.input_gate = nn.Parameter(torch.full((cfg.d_model,), float(cfg.input_injection_init)))
        self.state_log_decay = nn.Parameter(torch.zeros(cfg.d_model))
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)
        elif HAS_TRANSFORMER_ENGINE and isinstance(module, te.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.init_std)

    def _stable_recurrent_mix(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        # 对循环状态做有界混合，降低 recurrence steps 拉高后的状态漂移风险。
        decay = torch.sigmoid(self.state_log_decay.float()).to(dtype=x.dtype).view(1, 1, -1)
        gate = torch.tanh(self.input_gate.float()).to(dtype=x.dtype).view(1, 1, -1)
        return decay * x + gate * e

    def _autocast_compute_dtype(self, device_type: str) -> torch.dtype | None:
        if device_type == "cuda" and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        if device_type == "cpu" and torch.is_autocast_enabled("cpu"):
            return torch.get_autocast_dtype("cpu")
        return None

    def _chunked_ce_loss(
        self,
        hidden: torch.Tensor,
        target: torch.Tensor,
        head: nn.Module,
        chunk_size: int,
    ) -> torch.Tensor:
        """分块计算 cross-entropy，两条路径都显式用 ignore_index=-100 并以有效 token 数作分母。"""
        flat_hidden = hidden.reshape(-1, hidden.size(-1))
        flat_target = target.reshape(-1)
        total_items = flat_hidden.size(0)
        valid_items = torch.count_nonzero(flat_target != IGNORE_INDEX).clamp_min(1)
        if chunk_size <= 0 or chunk_size >= total_items:
            logits = head(flat_hidden)
            # 显式 ignore_index + reduction='sum' / valid_items，与分块路径归一化语义完全一致
            return F.cross_entropy(logits.float(), flat_target, ignore_index=IGNORE_INDEX, reduction="sum") / valid_items.to(dtype=torch.float32)

        def chunk_loss(features, targets):
            return F.cross_entropy(head(features).float(), targets, ignore_index=IGNORE_INDEX, reduction="sum")

        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, total_items, chunk_size):
            part = slice(start, start + chunk_size)
            # Without recomputation autograd keeps every chunk's FP32 log-softmax alive.
            if torch.is_grad_enabled():
                loss = checkpoint(chunk_loss, flat_hidden[part], flat_target[part],
                                  use_reentrant=False, preserve_rng_state=False)
            else:
                loss = chunk_loss(flat_hidden[part], flat_target[part])
            total = total + loss
        return total / valid_items.to(dtype=total.dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        recurrence_steps: int = 4,
        return_logits: bool = True,
        mtp_labels: torch.Tensor | None = None,
        mtp_weight: float = 0.0,
        logit_chunk_size: int = 0,
    ) -> dict[str, torch.Tensor]:
        _, seq_len = input_ids.shape
        recurrence_steps = int(recurrence_steps)
        if recurrence_steps < 1:
            raise ValueError("recurrence_steps 必须 >= 1")
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"seq_len={seq_len} 超过 max_seq_len={self.cfg.max_seq_len}")

        x = self.embed(input_ids)
        compute_dtype = self._autocast_compute_dtype(x.device.type)
        if compute_dtype is not None and compute_dtype != torch.float32:
            x = x.to(dtype=compute_dtype)
        e = x
        rope = self.rotary(seq_len, x.device, x.dtype)
        aux_loss = x.new_zeros(())
        residual_scale = 1.0 / math.sqrt(float(recurrence_steps)) if self.cfg.residual_scale_by_recurrence else 1.0

        for _ in range(recurrence_steps):
            x = self._stable_recurrent_mix(x, e)
            for block in self.blocks:
                if self.cfg.gradient_checkpointing and self.training:
                    # TE must restore FP8 scaling state during activation recomputation.
                    checkpoint_fn = te.distributed.checkpoint if self.cfg.use_fp8_linears and HAS_TRANSFORMER_ENGINE else checkpoint
                    x, block_aux = checkpoint_fn(
                        lambda hidden, blk=block: blk(hidden, rope, residual_scale),
                        x,
                        use_reentrant=False,
                    )
                else:
                    x, block_aux = block(x, rope, residual_scale)
                aux_loss = aux_loss + block_aux

        x = self.norm(x)
        logits = self.lm_head(x) if return_logits else x.new_empty(0)
        zero = x.new_zeros((), dtype=torch.float32)
        main_loss = zero
        mtp_loss = zero
        loss = zero

        if labels is not None:
            if return_logits:
                main_loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=IGNORE_INDEX, reduction="sum",
                ) / (labels != IGNORE_INDEX).sum().clamp_min(1)
                if mtp_labels is not None and mtp_weight > 0.0:
                    if self.mtp_head is None:
                        raise RuntimeError("mtp_weight > 0 需要在配置中启用 use_mtp_head")
                    mtp_logits = self.mtp_head(x)
                    mtp_loss = F.cross_entropy(
                        mtp_logits.float().reshape(-1, mtp_logits.size(-1)),
                        mtp_labels.reshape(-1),
                        ignore_index=IGNORE_INDEX, reduction="sum",
                    ) / (mtp_labels != IGNORE_INDEX).sum().clamp_min(1)
            else:
                main_loss = self._chunked_ce_loss(x, labels, self.lm_head, int(logit_chunk_size))
                if mtp_labels is not None and mtp_weight > 0.0:
                    if self.mtp_head is None:
                        raise RuntimeError("mtp_weight > 0 需要在配置中启用 use_mtp_head")
                    mtp_loss = self._chunked_ce_loss(x, mtp_labels, self.mtp_head, int(logit_chunk_size))
            loss = main_loss + aux_loss.float() / max(1, recurrence_steps * len(self.blocks))
            if mtp_labels is not None and mtp_weight > 0.0:
                loss = loss + float(mtp_weight) * mtp_loss

        out = {"loss": loss, "main_loss": main_loss, "mtp_loss": mtp_loss, "aux_loss": aux_loss}
        if return_logits:
            out["logits"] = logits
        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        recurrence_steps: int,
        temperature: float = 0.8,
        top_k: int = 50,
        stop_token_ids: tuple[int, ...] = (),
    ) -> torch.Tensor:
        self.eval()
        stop_set = set(int(x) for x in stop_token_ids)
        for _ in range(max_new_tokens):
            idx = input_ids[:, -self.cfg.max_seq_len :]
            logits = self(idx, recurrence_steps=recurrence_steps)["logits"][:, -1, :]
            if temperature <= 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits = logits.masked_fill(logits < vals[:, [-1]], float("-inf"))
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            if stop_set and all(int(x) in stop_set for x in next_id.view(-1).detach().cpu().tolist()):
                break
        return input_ids

    def num_parameters(self) -> int:
        return count_parameters(self)

    def set_rope_dtype(self, dtype: torch.dtype) -> None:
        self.rotary.set_compute_dtype(dtype)

    def set_use_flash_attn(self, enabled: bool) -> None:
        self.cfg.use_flash_attn = enabled
        for block in self.blocks:
            block.attn.use_flash_attn = enabled

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.cfg.gradient_checkpointing = bool(enabled)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
