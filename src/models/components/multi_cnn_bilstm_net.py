from typing import List

import torch
from torch import nn
import torch.nn.functional as F


class AttnPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 128, dropout: float = 0.0, tau: float = 1.0):
        super().__init__()
        if tau <= 0:
            raise ValueError("tau must be > 0.")
        self.tau = tau
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        scores = self.mlp(x).squeeze(-1)                # (B, T)
        w = torch.softmax(scores / self.tau, dim=1)     # (B, T)
        return (x * w.unsqueeze(-1)).sum(dim=1)         # (B, D)


class MHAttnPool(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, attn_dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Parameter(torch.randn(1, num_heads, dim))
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        B = x.size(0)
        q = self.q.expand(B, -1, -1)          # (B, H, D)
        y, _ = self.attn(q, x, x)             # (B, H, D)
        return y.reshape(B, -1)               # (B, H*D)


class MultiConvBiLSTMNet(nn.Module):
    """Multiple-CNN front-end (+ optional gating) + bidirectional LSTM encoder."""

    def __init__(
        self,
        input_channels: int = 4,
        conv_channels: int = 64,
        kernel_sizes: List[int] | None = None,
        conv_downstride: int = 1,
        conv_dropout: float = 0.0,
        use_gating: bool = False,
        gating_hidden: int = 128,
        gate_temperature: float = 1.0,
        hidden_size: int = 128,
        num_layers: int = 2,
        lstm_dropout: float = 0.1,
        pooling: str = "mean",              # "mean" | "topkmean" |"meanmax" | "attention" | "mh_attention"
        topk: int = 8,
        attn_dropout: float = 0.1,
        attn_tau: float = 1.0,
        mh_pool_heads: int = 4,
        num_classes: int = 18,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.output_dim = hidden_size * 2
        self.use_gating = use_gating
        self.gate_temperature = gate_temperature
        self.topk = topk

        # Validate pooling
        if pooling not in {"mean", "topkmean", "meanmax", "attention", "mh_attention"}:
            raise ValueError("pooling must be 'mean', 'topkmean', 'meanmax', 'attention', or 'mh_attention'.")
        self.pooling = pooling

        # Validate odd kernels
        kernel_sizes = kernel_sizes or [3, 5, 7, 15]
        if len(kernel_sizes) == 0:
            raise ValueError("kernel_sizes must be non-empty.")
        if any(ks % 2 == 0 for ks in kernel_sizes):
            raise ValueError("Kernel sizes must be odd.")
        self.num_convs = len(kernel_sizes)

        # Parallel conv bank
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=input_channels,
                    out_channels=conv_channels,
                    kernel_size=ks,
                    stride=1,
                    padding=ks // 2,
                )
                for ks in kernel_sizes
            ]
        )
        self.conv_activation = nn.GELU()
        self.conv_dropout = nn.Dropout(conv_dropout)

        # Gating
        if self.use_gating:
            self.gate_net = nn.Sequential(
                nn.Conv1d(conv_channels * self.num_convs, gating_hidden, kernel_size=1),
                nn.GELU(),
                nn.Conv1d(gating_hidden, self.num_convs, kernel_size=1),
            )

        # Project to hidden_size
        channels_dim = conv_channels * self.num_convs if not self.use_gating else conv_channels
        self.project = nn.Identity() if channels_dim == hidden_size else nn.Linear(channels_dim, hidden_size)
        self.embed_norm = nn.LayerNorm(hidden_size)

        # Downsample after projection
        if conv_downstride > 1:
            self.downsample_conv = nn.Conv1d(
                in_channels=hidden_size,
                out_channels=hidden_size,
                kernel_size=3,
                stride=conv_downstride,
                padding=1,
            )
            self.downsample_norm_activation = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.GELU(),
            )
        else:
            self.downsample_conv = None
            self.downsample_norm_activation = None

        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )

        # Pooling module and head input dim
        if self.pooling == "attention":
            self.pool = AttnPool(self.output_dim, hidden=128, dropout=attn_dropout, tau=attn_tau)
            head_in_dim = self.output_dim
        elif self.pooling == "mh_attention":
            self.pool = MHAttnPool(self.output_dim, num_heads=mh_pool_heads, attn_dropout=attn_dropout)
            head_in_dim = self.output_dim * mh_pool_heads
        elif self.pooling == "meanmax":
            self.pool = None
            head_in_dim = self.output_dim * 2
        elif self.pooling == "topkmean":
            head_in_dim = self.output_dim * 2
        else:  # "mean"
            head_in_dim = self.output_dim

        self.head = nn.Sequential(nn.LayerNorm(head_in_dim), nn.Linear(head_in_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Parallel conv features
        conv_feats = []
        for conv in self.convs:
            feat = conv(x)                      # (B, conv_channels, L)
            feat = self.conv_activation(feat)
            feat = self.conv_dropout(feat)
            conv_feats.append(feat)
        x = torch.cat(conv_feats, dim=1)        # (B, num_convs*conv_channels, L)

        # Gating
        if self.use_gating:
            gate_logits = self.gate_net(x)      # (B, num_convs, L)
            if self.gate_temperature != 1.0:
                gate_logits = gate_logits / self.gate_temperature
            weights = F.softmax(gate_logits, dim=1).unsqueeze(2)  # (B, num_convs, 1, L)
            feats_stack = torch.stack(conv_feats, dim=1)          # (B, num_convs, conv_channels, L)
            x = (feats_stack * weights).sum(dim=1)                # (B, conv_channels, L)

        # Project
        x = x.transpose(1, 2)                  # (B, L, channels_dim)
        x = self.project(x)                    # (B, L, hidden_size)
        x = self.embed_norm(x)

        # Downsample
        if self.downsample_conv is not None:
            x = x.transpose(1, 2)              # (B, hidden_size, L)
            x = self.downsample_conv(x)        # (B, hidden_size, L/stride)
            x = x.transpose(1, 2)              # (B, L/stride, hidden_size)
            x = self.downsample_norm_activation(x)

        # LSTM
        outputs, _ = self.lstm(x)              # (B, T, output_dim)

        # Pool
        if self.pooling == "mean":
            rep = outputs.mean(dim=1)          # (B, D)
        elif self.pooling == "meanmax":
            rep = torch.cat(
                [outputs.mean(dim=1), outputs.max(dim=1).values],
                dim=-1
            )                                   # (B, 2D)
        elif self.pooling == "topkmean":
            mean_rep = outputs.mean(dim=1)                 # (B, D)
            k = min(self.topk, outputs.size(1))
            vals, _ = outputs.topk(k=k, dim=1)
            topk_rep = vals.mean(dim=1)                    # (B, D)
            rep = torch.cat([mean_rep, topk_rep], dim=-1)  # (B, 2D)
        else:
            rep = self.pool(outputs)            # (B, D) or (B, H * D)
        return self.head(rep)


if __name__ == "__main__":
    dummy = torch.randn(2, 4, 200)
    for pooling in ["mean", "meanmax", "attention", "mh_attention"]:
        model = MultiConvBiLSTMNet(kernel_sizes=[3, 5, 7], pooling=pooling, mh_pool_heads=4)
        out = model(dummy)
        print(pooling, out.shape)
