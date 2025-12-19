from typing import Literal

import torch
from torch import nn


class ConvBiLSTMNet(nn.Module):
    """Conv front-end + bidirectional LSTM encoder for DNA sequence classification."""

    def __init__(
        self,
        input_channels: int = 4,
        conv_channels: int = 64,
        conv_kernel_size: int = 5,
        conv_stride: int = 1,
        conv_padding: int = 2,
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

        self.pooling = pooling
        self.hidden_size = hidden_size
        self.output_dim = hidden_size * 2  # bidirectional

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
            nn.Identity() if conv_channels == hidden_size else nn.Linear(conv_channels, hidden_size)
        )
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
        x = self.conv(x)
        x = self.conv_activation(x)
        x = self.conv_dropout(x)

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
    model = ConvBiLSTMNet()
    dummy = torch.randn(2, 4, 200)
    out = model(dummy)
    print(out.shape)
