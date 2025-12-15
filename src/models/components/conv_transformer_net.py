from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, theta: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors shaped (batch, heads, seq, dim)."""
    head_dim = q.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires an even head dimension.")

    half_dim = head_dim // 2
    device = q.device
    seq_len = q.shape[-2]

    inv_freq = 1.0 / (theta ** (torch.arange(0, half_dim, device=device, dtype=torch.float32) / half_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.einsum("l,d->ld", positions, inv_freq)  # (seq_len, half_dim)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, seq_len, half_dim)
    sin = freqs.sin()[None, None, :, :]  # (1, 1, seq_len, half_dim)

    def rotate(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        x_out = torch.empty_like(x)
        x_out[..., 0::2] = x1 * cos - x2 * sin
        x_out[..., 1::2] = x2 * cos + x1 * sin
        return x_out

    return rotate(q), rotate(k)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ff_mult: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        use_rope: bool = True,
        rope_theta: float = 10_000.0,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.use_rope = use_rope
        self.rope_theta = rope_theta

        self.attn_norm = nn.LayerNorm(d_model)
        self.ff_norm = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        ff_dim = int(d_model * ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )

        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = attn_dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        # Self-attention with optional RoPE.
        norm_x = self.attn_norm(x)
        q = self.q_proj(norm_x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(norm_x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(norm_x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q, k = apply_rotary_pos_emb(q, k, theta=self.rope_theta)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_dropout if self.training else 0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        x = x + self.dropout(self.out_proj(attn_out))

        # Feed-forward.
        ff_out = self.ff(self.ff_norm(x))
        x = x + self.dropout(ff_out)
        return x


class ConvTransformerNet(nn.Module):
    """Conv front-end + RoPE Transformer encoder for DNA sequence classification."""

    def __init__(
        self,
        input_channels: int = 4,
        conv_channels: int = 64,
        conv_kernel_size: int = 5,
        conv_stride: int = 1,
        conv_padding: int = 2,
        conv_dropout: float = 0.0,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        ff_mult: float = 4.0,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        use_rope: bool = True,
        rope_theta: float = 10_000.0,
        pooling: str = "mean",
        num_classes: int = 18,
    ) -> None:
        super().__init__()
        if pooling not in {"mean", "cls"}:
            raise ValueError("pooling must be either 'mean' or 'cls'.")
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads.")

        self.pooling = pooling
        self.num_classes = num_classes

        self.conv = nn.Conv1d(
            in_channels=input_channels,
            out_channels=conv_channels,
            kernel_size=conv_kernel_size,
            stride=conv_stride,
            padding=conv_padding,
        )
        self.conv_activation = nn.GELU()
        self.conv_dropout = nn.Dropout(conv_dropout)

        self.project = (
            nn.Identity() if conv_channels == d_model else nn.Linear(conv_channels, d_model)
        )
        self.embed_norm = nn.LayerNorm(d_model)

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    ff_mult=ff_mult,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    use_rope=use_rope,
                    rope_theta=rope_theta,
                )
                for _ in range(num_layers)
            ]
        )

        if pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        else:
            self.cls_token = None

        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, seq_len)
        x = self.conv(x)
        x = self.conv_activation(x)
        x = self.conv_dropout(x)

        x = x.transpose(1, 2)  # (batch, seq_len, channels)
        x = self.project(x)
        x = self.embed_norm(x)

        if self.pooling == "cls" and self.cls_token is not None:
            cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

        for layer in self.layers:
            x = layer(x)

        if self.pooling == "cls" and self.cls_token is not None:
            rep = x[:, 0]
        else:
            rep = x.mean(dim=1)

        logits = self.head(rep)
        return logits


if __name__ == "__main__":
    model = ConvTransformerNet()
    dummy = torch.randn(2, 4, 200)
    out = model(dummy)
    print(out.shape)
