"""Four-site Qwen disruption learned without any data from the tested language."""

import torch

LANGS = ("en", "fr", "zh")
ARMS = (
    "clean",
    "erase",
    "erase_random",
    "erase_restore",
    "shuffle",
    "shuffle_random",
    "shuffle_restore",
)


def align(lang, values):
    """Align the penultimate French noun subtokens with one conceptual position."""
    if lang not in LANGS or values.shape[-2] != (5 if lang == "fr" else 4):
        raise ValueError("Unexpected aligned sites")
    if lang != "fr":
        return values.float()
    x = values.float()
    return torch.cat(
        (x[..., :2, :], x[..., 2:4, :].sum(-2, keepdim=True) / 2**0.5, x[..., 4:, :]),
        dim=-2,
    )


def _unit(x):
    length = x.norm(dim=-1, keepdim=True)
    if not torch.all(torch.isfinite(length) & (length > 1e-6)):
        raise ValueError("Invalid contrast")
    return x / length


def fit_foreign(target, source_pairs, seed):
    """Input shape per source is [64 worlds, missed/seen, tokens, hidden]."""
    sources = tuple(l for l in LANGS if l != target)
    if target not in LANGS or set(source_pairs) != set(sources):
        raise ValueError("Fit requires exactly the other two languages")
    if any(v.ndim != 4 or v.shape[:2] != (64, 2) for v in source_pairs.values()):
        raise ValueError("Incomplete fit pairs")
    x = torch.stack([align(l, source_pairs[l]) for l in sources])
    means = x.mean(1)
    contrast = means[:, 1] - means[:, 0]
    axis = _unit(_unit(contrast).sum(0))
    center = (means.mean((0, 1)) * axis).sum(-1)
    rng = torch.Generator(device=axis.device).manual_seed(seed)
    noise = torch.randn(axis.shape, device=axis.device, generator=rng)
    random = _unit(noise - (axis * noise).sum(-1, keepdim=True) * axis)
    return {"axis": axis, "random": random, "center": center}


def project(lang, x, basis):
    return (align(lang, x) * basis).sum(-1)


def lift(lang, z, basis):
    x = z.unsqueeze(-1) * basis
    if lang == "fr":
        noun = x[..., 2:3, :] / 2**0.5
        return torch.cat((x[..., :2, :], noun, noun, x[..., 3:, :]), dim=-2)
    if lang not in LANGS:
        raise ValueError(lang)
    return x


def permutation(n, queries, reverse):
    """Permute two linked worlds. Keep question and decorrelate access."""
    if n != 4 * queries:
        raise ValueError("A batch must contain one pair of worlds")
    index = torch.arange(n).reshape(2, 2, queries).flip(0)
    index[int(reverse)] = index[int(reverse)].flip(0)
    return index.flatten()


def intervene(x, lang, state, arm, donor=None):
    """Ablate, perturb orthogonally at the same dose, or reinstate the clean signal."""
    if arm not in ARMS:
        raise ValueError(arm)
    axis = state["axis"]
    before = project(lang, x, axis)
    if arm == "clean":
        return x, before, before, before, before, torch.zeros_like(before)
    if arm.startswith("erase"):
        desired = state["center"].expand_as(before)
    else:
        if donor is None:
            raise ValueError("Shuffled disruption needs a permutation")
        desired = before[donor]
    delta = desired - before
    direction = state["random"] if arm.endswith("random") else axis
    change = lift(lang, delta, direction)
    disrupted = (x.float() + change).to(x.dtype)
    mid = project(lang, disrupted, axis)
    edited = disrupted
    if arm.endswith("restore"):
        edited = (disrupted.float() + lift(lang, before - mid, axis)).to(x.dtype)
    return edited, before, desired, mid, project(lang, edited, axis), delta.abs()
