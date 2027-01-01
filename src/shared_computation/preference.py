"""Geometry and interventions for the observation versus preference comparison."""

import torch


def geometry(p, a):
    p, a = p.double().flatten(), a.double().flatten()
    pn, an = p.norm(), a.norm()
    if not (pn > 1e-8 and an > 1e-8):
        raise ValueError("Degenerate contrast")
    return {
        "preference_norm": pn.item(),
        "access_norm": an.item(),
        "ratio": (pn / an).item(),
        "cosine": (p @ a / pn / an).item(),
        "projection": (p @ a / (a @ a)).item(),
    }


def projected(x, basis):
    return ((x.flatten() @ basis.T) @ basis).reshape_as(x)


def shifts(p, a, basis, seed=30):
    """Match the norm of the concatenated vector, preserving relative site weights."""

    def match(x, ref):
        if not x.norm() > 1e-6:
            raise ValueError("Degenerate edit")
        return x * (ref.norm() / x.norm())

    matched = match(p, a)
    perp = p - a * ((p * a).sum() / a.square().sum())
    noise = torch.randn(a.shape, generator=torch.Generator().manual_seed(seed))
    aa, pp = projected(a, basis), projected(p, basis)
    return {
        "clean": torch.zeros_like(a),
        "seeing": a,
        "preference": p,
        "matched": matched,
        "orthogonal": match(perp, a),
        "reverse": -matched,
        "random": match(noise, a),
        "seeing4": aa,
        "preference4": pp,
        "matched4": match(pp, aa),
    }
