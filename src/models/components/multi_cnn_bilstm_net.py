from typing import List, Literal

import torch
from torch import nn


class MultiConvBiLSTMNet(nn.Module):
    """Multiple-CNN front-end (concatenated) + bidirectional LSTM encoder."""

    def __init__(
        self,
        input_channels: int = 4,
        conv_channels: int = 64,
        kernel_sizes: List[int] | None = None,
        conv_stride: int = 1,
        conv_padding: int | str | None = "auto",
        conv_dropout: float = 0.0,
        hidden_size: int = 128,
        num_layers: int = 2,
        lstm_dropout: float = 0.1,
        pooling: Literal["mean", "cls"] = "mean",
        num_classes: int = 18,
    ) -> None:
        super().__init__()
        if pooling not in {"mean", "cls"}:
            raise ValueError("pooling must be either 'mean' or 'cls'.")

        kernel_sizes = kernel_sizes or [5]
        if len(kernel_sizes) == 0:
            raise ValueError("kernel_sizes must contain at least one size.")

        self.pooling = pooling
        self.hidden_size = hidden_size
        self.output_dim = hidden_size * 2  # bidirectional
        self.num_convs = len(kernel_sizes)

        def _padding_for_kernel(kernel_size: int) -> int:
            if conv_padding == "auto" or conv_padding is None:
                return kernel_size // 2
            if isinstance(conv_padding, int):
                return conv_padding
            raise ValueError("conv_padding must be 'auto', int, or None.")

        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=input_channels,
                    out_channels=conv_channels,
                    kernel_size=ks,
                    stride=conv_stride,
                    padding=_padding_for_kernel(ks),
                )
                for ks in kernel_sizes
            ]
        )
        self.conv_activation = nn.GELU()
        self.conv_dropout = nn.Dropout(conv_dropout)

        embed_dim = conv_channels * len(kernel_sizes)
        self.project = nn.Identity() if embed_dim == hidden_size else nn.Linear(embed_dim, hidden_size)
        self.embed_norm = nn.LayerNorm(hidden_size)

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )

        if pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_size))
        else:
            self.cls_token = None

        self.head = nn.Sequential(nn.LayerNorm(self.output_dim), nn.Linear(self.output_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, seq_len)
        conv_feats = []
        for conv in self.convs:
            feat = conv(x)
            feat = self.conv_activation(feat)
            feat = self.conv_dropout(feat)
            conv_feats.append(feat)

        x = torch.cat(conv_feats, dim=1)  # (B, N*C, L)

        x = x.transpose(1, 2)  # (batch, seq_len, channels)
        x = self.project(x)
        x = self.embed_norm(x)

        if self.pooling == "cls" and self.cls_token is not None:
            cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)

        outputs, _ = self.lstm(x)

        if self.pooling == "cls" and self.cls_token is not None:
            rep = outputs[:, 0]
        else:
            rep = outputs.mean(dim=1)

        logits = self.head(rep)
        return logits


if __name__ == "__main__":
    model = MultiConvBiLSTMNet(kernel_sizes=[3, 5, 7])
    dummy = torch.randn(2, 4, 200)
    out = model(dummy)
    print(out.shape)
