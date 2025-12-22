import torch
import torch.nn as nn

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