import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LocalVolMLP(nn.Module):
    """Small positive local-vol network sigma(tau, S) for inverse-PDE training."""

    def __init__(
        self,
        in_dim: int = 2,
        width: int = 64,
        depth: int = 3,
        dropout: float = 0.0,
        sigma_min: float = 1e-3,
        sigma_max: Optional[float] = None,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.sigma_min = float(sigma_min)
        self.sigma_max = None if sigma_max is None else float(sigma_max)

        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(width, width),
            )
            for _ in range(max(depth - 1, 1))
        ])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 2 and x.size(1) == self.in_dim
        h = F.silu(self.in_proj(x))
        for block in self.blocks:
            h = F.silu(self.norm(h + block(h)))
        raw = self.head(h)
        if self.sigma_max is None:
            return self.sigma_min + F.softplus(raw)
        sigma_range = max(self.sigma_max - self.sigma_min, 1e-6)
        return self.sigma_min + sigma_range * torch.sigmoid(raw)
