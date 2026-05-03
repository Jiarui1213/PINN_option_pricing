import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from x_transformers import Encoder as XEncoder
except ImportError:
    XEncoder = None


class NativeFeatureEncoder(nn.Module):
    """Dependency-free fallback when x_transformers is unavailable."""

    def __init__(self, d_model: int, depth: int, heads: int, ff_mult: int, dropout: float = 0.0):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * ff_mult,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class ResidualMLP(nn.Module):
    """Smooth low-dimensional backbone better suited for PINN second derivatives."""

    def __init__(self, in_dim: int, width: int, depth: int, dropout: float = 0.0):
        super().__init__()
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
        h = F.silu(self.in_proj(x))
        for block in self.blocks:
            h = F.silu(self.norm(h + block(h)))
        return self.head(h)

class XTransformerPricer(nn.Module):
    """
    Input: x [N, D] (e.g., D=3 for (tau, S, K))
    Supports either a PINN-friendly residual MLP backbone or a transformer-style encoder.
    Output: price [N, 1]
    """
    def __init__(
        self,
        in_dim: int,
        d_model: int,
        depth: int,
        heads: int,
        ff_mult: int,
        dropout: float = 0.0,
        backbone: str = "mlp",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.backbone = backbone

        if backbone == "mlp":
            self.pricer = ResidualMLP(
                in_dim=in_dim,
                width=d_model,
                depth=depth,
                dropout=dropout,
            )
        else:
            self.token_embed = nn.Linear(1, d_model)
            self.feature_pos = nn.Parameter(torch.zeros(1, in_dim, d_model))
            if XEncoder is not None:
                self.encoder = XEncoder(
                    dim=d_model,
                    depth=depth,
                    heads=heads,
                    ff_mult=ff_mult,
                    attn_dropout=dropout,
                    ff_dropout=dropout
                )
            else:
                self.encoder = NativeFeatureEncoder(
                    d_model=d_model,
                    depth=depth,
                    heads=heads,
                    ff_mult=ff_mult,
                    dropout=dropout,
                )

            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dim() == 2 and x.size(1) == self.in_dim
        if self.backbone == "mlp":
            raw = self.pricer(x)
        else:
            h = self.token_embed(x.unsqueeze(-1))      # [N, D, d_model]
            h = h + self.feature_pos
            h = self.encoder(h)                        # [N, D, d_model]
            h = h.mean(dim=1)                          # [N, d_model]
            raw = self.head(h)
        return F.softplus(raw)                         # [N, 1]
