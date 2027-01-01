"""Orthogonal decompositions of signed full-state edits and matched verb controls."""

import numpy as np
import torch


def length_match(v, ref):
    if v.norm() < 1e-8:
        raise ValueError("Degenerate direction")
    return v * (ref.norm() / v.norm())


def residual(x, axis):
    if x.shape != axis.shape or axis.norm() < 1e-8:
        raise ValueError("Invalid axis")
    return x - axis * ((axis * x).sum() / axis.square().sum())


def span_residual(x, bank):
    flat = bank.flatten(1).double()
    q, r = torch.linalg.qr(flat.T, mode="reduced")
    if r.diagonal().abs().min() < 1e-6 or len(bank) > x.numel():
        raise ValueError("Rank deficient bank")
    return (
        (x.double().flatten() - q @ (q.T @ x.double().flatten())).view_as(x).to(x.dtype)
    )


def matched_rotation(x, remaining, noise):
    """Match the length and angle of an orthogonal residual with random azimuth."""
    parallel = x * ((x * remaining).sum() / x.square().sum())
    return parallel + length_match(residual(noise, x), remaining - parallel)


def pairing(seed=30):
    """Separate disjoint, oriented pairs within each group and polarity."""
    rng = np.random.default_rng(seed)
    return np.array(
        [[rng.permutation(8).reshape(4, 2) + 8 * g for g in range(4)] for _ in range(2)]
    )


def random_differences(means, seed=30):
    if means.shape[:2] != (32, 2):
        raise ValueError("Expected 32 verbs and two polarities")
    return torch.stack(
        [
            means[i, v] - means[j, v]
            for v, pairs in enumerate(pairing(seed))
            for i, j in pairs.reshape(-1, 2)
        ]
    )


def shifts(seeing, liking, means):
    bank = means[:, 1] - means[:, 0]
    general = bank.mean(0)
    noise = random_differences(means).mean(0)
    kept = residual(seeing, general)
    outside = span_residual(seeing, bank)
    local = torch.stack([residual(x, a) for x, a in zip(seeing, general, strict=True)])
    return {
        "clean": torch.zeros_like(seeing),
        "seeing": seeing,
        "minus_liking": residual(seeing, liking),
        "minus_mean": kept,
        "minus_mean_scaled": length_match(kept, seeing),
        "shorter_seeing": length_match(seeing, kept),
        "angle_control": matched_rotation(seeing, kept, noise),
        "negation": general,
        "negation_scaled": length_match(general, seeing),
        "random_difference": length_match(noise, seeing),
        "per_token": local,
        "minus_span": outside,
        "minus_span_scaled": length_match(outside, seeing),
        "span_angle_control": matched_rotation(seeing, outside, noise),
    }
