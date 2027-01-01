"""Interventions on a single semantic token per row of a padded batch."""

from contextlib import contextmanager

import torch


@contextmanager
def at_positions(layer, positions, transform):
    """Temporarily transform [batch, hidden] slices. Positions include padding."""

    def hook(_layer, _inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        cols = torch.as_tensor(positions, device=h.device)
        if (
            h.ndim != 3
            or cols.shape != (len(h),)
            or cols.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected one integer token position per batch row")
        rows = torch.arange(len(h), device=h.device)
        old = h[rows, cols]
        new = transform(old)
        if new.shape != old.shape:
            raise ValueError("Replacement must match [batch, hidden]")
        changed = h.clone()
        changed[rows, cols] = new.to(h)
        return (changed, *output[1:]) if isinstance(output, tuple) else changed

    handle = layer.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def contrast(h, delta, u, alpha=1.0):
    """Apply a detached donor difference in an orthonormal column basis."""
    with torch.autocast(h.device.type, enabled=False):
        u = u.float()
        shift = (delta.detach().float() @ u) @ u.T
        return (h.float() + alpha * shift).to(h.dtype)


def replace(h, donor, u):
    """Swap projected coordinates, preserving gradients through the recipient."""
    with torch.autocast(h.device.type, enabled=False):
        u = u.float()
        diff = donor.detach().float() - h.float()
        return (h.float() + (diff @ u) @ u.T).to(h.dtype)


def random_shift(shift, generator):
    """Draw a separate random direction per row with the same perturbation norm."""
    noise = torch.randn(shift.shape, device=shift.device, generator=generator)
    scale = shift.float().norm(dim=-1, keepdim=True)
    return (torch.nn.functional.normalize(noise, dim=-1) * scale).to(shift.dtype)
