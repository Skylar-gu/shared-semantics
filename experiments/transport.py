"""Development contrast transport with disjoint basis and map training worlds."""

import json
from itertools import product
from pathlib import Path

import torch
import yaml
from calibration import (
    evaluate,
    fingerprint,
    load_basis,
    options,
    passes,
    replay_challenge,
    start,
)

from shared_computation import model
from shared_computation.cache import atomic, save
from shared_computation.cli import digest
from shared_computation.mapping import fit_map
from shared_computation.patch import random_shift
from shared_computation.pilot import clock, profile
from shared_computation.render import render
from shared_computation.selective import QUERIES, Assay
from shared_computation.splits import build_split


def projection(basis, lang):
    """The columns of the returned token-to-coordinate matrix are orthonormal."""
    mixing = torch.eye(4, device=basis.device)
    if lang == "fr":
        mixing = mixing[[0, 1, 2, 2, 3]]
        mixing[2:4] /= 2**0.5
    if len(basis) != len(mixing) or not torch.allclose(
        basis.norm(dim=1), torch.ones_like(basis[:, 0]), atol=1e-5
    ):
        raise ValueError("Invalid local basis")
    return basis, mixing


def coordinates(x, chart):
    basis, mixing = chart
    return (x.float() * basis).sum(-1) @ mixing


def expand(z, chart):
    basis, mixing = chart
    return (z @ mixing.T).unsqueeze(-1) * basis


def mapping_panel(langs):
    eligible = [
        w for w in build_split(30, "fit") if len(w["variants"]["0"]["events"]) == 1
    ]
    worlds = eligible[64:128]
    if len(worlds) != 64:
        raise ValueError("Need independent map data")
    matches = {w["world_id"]: worlds[i ^ 1]["world_id"] for i, w in enumerate(worlds)}
    rows = [
        render(w, l, "explicit", "observer", v)
        for w, l, v in product(worlds, langs, (False, True))
    ]
    return worlds, matches, rows


def verify_sites(task, tok, lang):
    endings = {
        "fr": [" ce", " dé", "placement", ".\n"],
        "en": [" this", " move", ".\n"],
        "zh": ["这次", "移动", "。\n"],
    }
    for r in task.data.values():
        pieces = [tok.decode([r["ids"][r["positions"][s]]]) for s in task.sites[1:]]
        if pieces != endings[lang]:
            raise ValueError(f"Unmatched event span {pieces}")


def fit_maps(coords, ids):
    allowed = [
        w["world_id"]
        for w in build_split(30, "fit")
        if len(w["variants"]["0"]["events"]) == 1
    ][64:128]
    if ids != [w for w in allowed for _ in range(2)]:
        raise ValueError("Map and DAS fits overlap or rows are not paired")
    rng = torch.Generator().manual_seed(30)
    maps = {}
    for source, x in coords.items():
        for target, y in coords.items():
            if source == target:
                continue
            q, error = fit_map(x, y, ids, allowed)
            perm = torch.randperm(len(ids), generator=rng)
            shuffled, shuf_error = fit_map(x, y[perm], ids, allowed)
            rand, tri = torch.linalg.qr(torch.randn(4, 4, generator=rng))
            maps[source, target] = {
                "mapped": q,
                "error": error,
                "shuffled": shuffled,
                "shuffled_error": shuf_error,
                "random_map": rand * tri.diag().sign(),
                "permutation": perm,
            }
    return maps


def load_gate(path, bases):
    config = json.loads((path / "manifest.json").read_text())
    status = json.loads((path / "status.json").read_text())
    if status["manifest"] != digest(config) or config["inputs"]["panels"][
        "fresh"
    ] != digest(replay_challenge(path)):
        raise ValueError("Development panel changed")
    for lang in status["qualified"]:
        if config["inputs"]["bases"][lang] != fingerprint(bases / lang / "basis.pt"):
            raise ValueError("Basis changed")
        for which in ["dev", "fresh"]:
            g = status["results"][lang]
            trial = g[which]
            if not passes(
                trial["trials"][str(g["scale"])], [trial["random"], trial["reverse"]]
            ):
                raise ValueError("Invalid qualification")
    return {l: status["results"][l]["scale"] for l in sorted(status["qualified"])}


@torch.no_grad()
def main():
    parser = options()
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration"))
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    scales = load_gate(args.calibration, args.bases)
    if "en" not in scales or len(scales) < 2:
        raise ValueError("Need English and a qualified second language")
    fit = mapping_panel(scales)
    dev = replay_challenge(args.calibration)
    info = {
        "map": digest(fit),
        "dev": digest(dev),
        "scales": scales,
        "calibration": fingerprint(args.calibration / "status.json"),
    }
    status = start(
        args, cfg, [Path(__file__), Path(__file__).with_name("calibration.py")], info
    )
    basis = {l: load_basis(args.bases, l, cfg) for l in scales}
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    begin = clock()
    torch.cuda.reset_peak_memory_stats()
    coords = {}
    local = {}
    common = {}
    for l in scales:
        local[l] = projection(basis[l].to(net.device), l)
        native = basis["en"][[0, 1, 2, 2, 3]] if l == "fr" else basis["en"]
        common[l] = projection(native.to(net.device), l)
        task = Assay(net, tok, fit, l, ["observer"])
        verify_sites(task, tok, l)
        keys = [(w, v) for w in fit[1] for v in (False, True)]
        coords[l] = coordinates(
            torch.stack([task.vectors[k] for k in keys]), local[l]
        ).cpu()
    ids = [k[0] for k in keys]
    maps = fit_maps(coords, ids)
    atomic(args.out / "maps.pt", {"maps": maps, "ids": ids, "coordinates": coords})
    save(
        args.out / "geometry.json",
        {
            s + "-" + t: {k: v for k, v in x.items() if isinstance(v, float)}
            for (s, t), x in maps.items()
        },
    )
    tasks = {l: Assay(net, tok, dev, l, QUERIES) for l in scales}
    for l, t in tasks.items():
        verify_sites(t, tok, l)
    results = status["results"]

    def arm(source, target, name, noise=False):
        a, b = tasks[source], tasks[target]
        charts = common if name == "native" else local
        q = (
            torch.eye(4)
            if source == target or name == "native"
            else maps[source, target][name]
        )

        def shift(chunk, i):
            z = coordinates(a.delta(chunk), charts[source])
            dx = scales[target] * expand(z @ q.to(net.device), charts[target])
            if noise:
                return random_shift(
                    dx[::4], torch.Generator(device=net.device).manual_seed(30 + i)
                ).repeat_interleave(4, dim=0)
            return dx

        key = f"{source}-{target}-{name}" + ("-noise" if noise else "")
        result = evaluate(b, target, args.out / "predictions", key, shift, donor=a)
        results[key] = result
        print(key, result, flush=True)
        save(args.out / "status.json", status)
        return result

    status["within"] = {}
    for l in scales:
        for name in ("mapped", "native"):
            real = arm(l, l, name)
            sham = arm(l, l, name, True)
            status["within"][l + "-" + name] = passes(real, [sham])
    for s, t in product(scales, repeat=2):
        if s == t:
            continue
        for name in ("native", "mapped", "random_map", "shuffled"):
            arm(s, t, name)
    status["reason"] = (
        "Exploratory one-move engineering check. Failed within-language ceilings invalidate corresponding comparisons."
    )
    tokens = sum(r["tokens"] for r in dev[2] if r["language"] in scales) * (
        1 + len(results) // len(scales)
    )
    status["profile"] = profile(begin, tokens + sum(r["tokens"] for r in fit[2]))
    save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
