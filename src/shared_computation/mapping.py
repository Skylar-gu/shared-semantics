"""Fit an orthogonal alignment of independently learned contrast spaces."""

import torch

from .das import require_fit


@torch.no_grad()
def procrustes(x, y):
    """Solve centered X Q ≈ Y for row-major pairs. No labels are used."""
    if x.ndim != 2 or x.shape != y.shape or len(x) <= x.shape[1]:
        raise ValueError("Need equal coordinate matrices with more rows than columns")
    with torch.autocast(x.device.type, enabled=False):
        x, y = x.float(), y.float()
        cross = (x - x.mean(0)).T @ (y - y.mean(0))
        left, singular, right_t = torch.linalg.svd(cross, full_matrices=False)
        if singular[-1] <= torch.finfo(x.dtype).eps * len(singular) * singular[0]:
            raise ValueError("Rank deficient alignment")
        return left @ right_t


def fit_map(x, y, ids, allowed_ids):
    """Return a map and fit residual after checking matched world membership."""
    if len(ids) != len(x):
        raise ValueError("Need an ID for each aligned row")
    require_fit(ids, allowed_ids)
    q = procrustes(x, y)
    error = x.float() @ q - y.float()
    return q, (error - error.mean(0)).square().mean().sqrt().item()


def mapped(h, delta, source_basis, target_basis, q, alpha=1.0):
    """Fit centering offsets cancel in differences between source activations."""
    with torch.autocast(h.device.type, enabled=False):
        shift = (
            (delta.detach().float() @ source_basis.float()) @ q.float()
        ) @ target_basis.float().T
        return (h.float() + alpha * shift).to(h.dtype)
