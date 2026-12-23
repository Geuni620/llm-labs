"""Modern Decoder-Only Transformer (GPT) in PyTorch.

Architecture (modern recipe matching Part 3 study notes):
- Pre-Norm with RMSNorm (no mean subtraction; residual path bypasses normalized sublayers)
- Fused wqkv projection -> head split -> QK-Norm (RMSNorm) + RoPE on Q, K only (V bypasses)
- Scaled Dot-Product Attention (supports pure causal or 2D causal + paragraph-boundary mask)
- SwiGLU FFN: w_down(SiLU(w_gate(x)) * w_up(x))
- Final RMSNorm -> lm_head (unembedding Linear; optional weight tying with tok_emb)
- Training stabilization: optional z-loss on valid targets (`z_loss_coef`, default 1e-4),
  cleanly separable from pure Cross-Entropy for exact val PPL / BPB evaluation
- Inference optimization: when `targets is None`, projects only the last token `x[:, [-1], :]`
  through `lm_head` unless `return_all_logits=True`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import IGNORE_INDEX


@dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int = 32_768
    block_size: int = 256
    d_model: int = 384
    n_layers: int = 12
    n_heads: int = 6
    d_ff: int = 1024
    rope_theta: float = 10_000.0
    norm_eps: float = 1e-6
    tie_weights: bool = True
    bias: bool = False
    z_loss_coef: float = 1e-4

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.z_loss_coef < 0.0:
            raise ValueError(f"z_loss_coef must be >= 0.0, got {self.z_loss_coef}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


class LossComponents(NamedTuple):
    """Separates pure Cross-Entropy from auxiliary z-loss for exact PPL/BPB evaluation."""

    total_loss: torch.Tensor
    ce_loss: torch.Tensor
    z_loss: torch.Tensor
    ce_nll_sum: torch.Tensor
    num_valid_targets: int


def compute_loss_components(
    logits: torch.Tensor,
    targets: torch.Tensor,
    z_loss_coef: float = 0.0,
    ignore_index: int = IGNORE_INDEX,
) -> LossComponents:
    """Compute pure Cross-Entropy and auxiliary z-loss over valid targets only.

    z-loss formula (PaLM / modern LLM recipe):
        z_loss = mean(logsumexp(logits_valid, dim=-1).float() ** 2)
    """
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    valid_mask = flat_targets != ignore_index
    num_valid = int(valid_mask.sum().item())

    if num_valid == 0:
        zero = flat_logits.sum() * 0.0
        return LossComponents(
            total_loss=zero,
            ce_loss=zero,
            z_loss=zero,
            ce_nll_sum=zero,
            num_valid_targets=0,
        )

    valid_logits = flat_logits[valid_mask]
    valid_targets = flat_targets[valid_mask]

    ce_nll_sum = F.cross_entropy(valid_logits, valid_targets, reduction="sum")
    ce_loss = ce_nll_sum / num_valid

    if z_loss_coef > 0.0:
        lse = torch.logsumexp(valid_logits.float(), dim=-1)
        z_loss = (lse * lse).mean().to(ce_loss.dtype)
        total_loss = ce_loss + z_loss_coef * z_loss
    else:
        z_loss = ce_loss.new_zeros(())
        total_loss = ce_loss

    return LossComponents(
        total_loss=total_loss,
        ce_loss=ce_loss,
        z_loss=z_loss,
        ce_nll_sum=ce_nll_sum,
        num_valid_targets=num_valid,
    )


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no mean centering, no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(orig_dtype) * self.weight


def precompute_rope_freqs(
    seq_len: int,
    head_dim: int,
    theta: float = 10_000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) tables of shape (1, 1, seq_len, head_dim // 2) in float32."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half)
    )
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    return angles.cos()[None, None, :, :], angles.sin()[None, None, :, :]


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary position embedding to Q or K of shape (B, H, T, D)."""
    orig_dtype = x.dtype
    x_f32 = x.float()
    x1, x2 = x_f32.chunk(2, dim=-1)
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.cat((y1, y2), dim=-1).to(orig_dtype)


class MultiHeadCausalAttention(nn.Module):
    """Fused wqkv Multi-Head Attention with QK-Norm & RoPE on Q, K only (V bypasses)."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model

        self.wqkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, C = x.shape

        # 1. Fused linear projection -> split into Q, K, V each (B, T, C)
        q, k, v = self.wqkv(x).split(C, dim=-1)

        # 2. Head split & axis swap -> (B, H, T, head_dim)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 3. Modern recipe: QK-Norm + RoPE on Q and K only; V bypasses directly to weighted sum
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)

        # 4. Scaled Dot-Product Attention
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False
            )

        # 5. Concat heads (B, H, T, head_dim) -> (B, T, C) -> output projection wo
        y = y.transpose(1, 2).reshape(B, T, C)
        return self.wo(y)


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network: w_down(SiLU(w_gate(x)) * w_up(x))."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block with residual connections around Attention and SwiGLU FFN."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = MultiHeadCausalAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, attn_mask=attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class ModernGPT(nn.Module):
    """Decoder-only Transformer language model following Part 3 modern recipe."""

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        # lm_head is the unembedding Linear layer (logits only; softmax is outside)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(cfg.block_size, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def _init_weights(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = (
                    residual_std
                    if (name.endswith(".wo") or name.endswith(".w_down"))
                    else 0.02
                )
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _get_rope(
        self, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len <= self.rope_cos.shape[2]:
            return (
                self.rope_cos[:, :, :seq_len, :],
                self.rope_sin[:, :, :seq_len, :],
            )
        # Structurally supports sequences longer than block_size via on-the-fly RoPE
        return precompute_rope_freqs(
            seq_len, self.cfg.head_dim, self.cfg.rope_theta, device=device
        )

    def forward_features(
        self,
        idx: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run embedding + Transformer blocks + final RMSNorm -> (B, T, d_model)."""
        _, T = idx.shape
        x = self.tok_emb(idx)
        cos, sin = self._get_rope(T, idx.device)

        for block in self.blocks:
            x = block(x, cos, sin, attn_mask=attn_mask)

        return self.final_norm(x)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        *,
        return_all_logits: bool = False,
        include_z_loss: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        - Training (`targets is not None`): projects all T positions and returns
          `(logits, total_loss)` where `total_loss = ce_loss + z_loss_coef * z_loss`
          when `include_z_loss=True and z_loss_coef > 0`, else pure `ce_loss`.
        - Inference (`targets is None`): projects only the last token `x[:, [-1], :]`
          by default -> shape `(B, 1, vocab_size)`, unless `return_all_logits=True`.
        """
        x = self.forward_features(idx, attn_mask=attn_mask)

        if targets is None:
            if return_all_logits:
                return self.lm_head(x), None
            return self.lm_head(x[:, [-1], :]), None

        logits = self.lm_head(x)  # (B, T, vocab_size)
        coef = self.cfg.z_loss_coef if include_z_loss else 0.0
        loss_parts = compute_loss_components(logits, targets, z_loss_coef=coef)
        return logits, loss_parts.total_loss

    def forward_with_metrics(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        *,
        include_z_loss: bool = True,
    ) -> tuple[torch.Tensor, LossComponents]:
        """Forward pass returning both logits and separate CE / z-loss components."""
        x = self.forward_features(idx, attn_mask=attn_mask)
        logits = self.lm_head(x)
        coef = self.cfg.z_loss_coef if include_z_loss else 0.0
        parts = compute_loss_components(logits, targets, z_loss_coef=coef)
        return logits, parts

    def parameter_breakdown(self) -> dict[str, int]:
        """Count unique trainable parameters (correctly accounting for weight tying)."""
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        emb = self.tok_emb.weight.numel()
        return {
            "total": total,
            "embedding": emb,
            "non_embedding": total - emb,
        }
