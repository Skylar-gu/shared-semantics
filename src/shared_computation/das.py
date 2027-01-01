"""Low-rank trainable distributed alignment, with frozen donor contrasts."""

import torch
from torch import nn

from .patch import contrast


def require_fit(ids, allowed_ids):
    """Check all donors and recipients against a manifest's fit allowlist."""
    ids = set(ids)
    if not ids or not ids.issubset(allowed_ids):
        raise ValueError("Missing world IDs or world outside the fit split")


class DAS(nn.Module):
    """Column-orthonormalized FP32 basis. Only A is optimized."""

    def __init__(self, hidden_size, rank, seed=0):
        super().__init__()
        if not 1 <= rank <= hidden_size:
            raise ValueError("Expected 1 <= rank <= hidden_size")
        rng = torch.Generator(device="cpu").manual_seed(seed)
        initial = torch.randn(
            hidden_size, rank, generator=rng, device="cpu", dtype=torch.float32
        )
        self.A = nn.Parameter(initial / hidden_size**0.5)

    def basis(self):
        return torch.linalg.qr(self.A.float(), mode="reduced").Q

    def forward(self, h, delta, alpha=1.0):
        return contrast(h, delta, self.basis(), alpha)
