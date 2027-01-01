"""Frozen block-20 common coordinates, unit gain, development only.

The primary arm transplants four absolute donor coordinates. Contrast uses
both donor variants. Fixed supplies the desired sign externally and uses a
single seed-30 pooled vector. Neither diagnostic is a single-state transplant.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from calibration import (
    evaluate,
    fingerprint,
    options,
    replay_challenge,
    start,
    summarize,
)
from component_study import LANGS, load, observer_frame
from transport import coordinates, expand, projection, verify_sites
from transport_report import read

from shared_computation import model
from shared_computation.cache import atomic, save
from shared_computation.cli import digest
from shared_computation.patch import random_shift
from shared_computation.pilot import clock, profile
from shared_computation.selective import LAYER, QUERIES, Assay, training_panel

DONOR = ("opposite", "same", "contrast")
LOCAL = ("identity", "opposite", "same", "random", "fixed", "contrast")
PLAN = [(l, l, a) for l in LANGS for a in LOCAL] + [
    (s, t, a) for t in LANGS for s in LANGS if s != t for a in DONOR
]


def chart(lines, lang):
    return projection(lines[[0, 1, 2, 2, 3]] if lang == "fr" else lines, lang)


def pooled(fits):
    """Mean of 192 paired, unnormalized, seen-minus-missed fit contrasts."""
    if set(fits) != set(LANGS) or any(x.shape != (64, 2, 4) for x in fits.values()):
        raise ValueError("Expected 64 pairs per language")
    x = torch.stack([fits[l] for l in LANGS])
    return (x[:, :, 1] - x[:, :, 0]).mean(dim=(0, 1))


def delta(arm, states, source, target, matches, keys, fixed):
    """Only one donor state is read for each absolute transplant."""

    def edit(w, v):
        if arm == "fixed":
            return -fixed if v else fixed
        if arm == "identity":
            return torch.zeros_like(fixed)
        d = matches[w]
        if arm == "contrast":
            return states[source][d, not v] - states[source][d, v]
        if arm not in ("opposite", "same", "random"):
            raise ValueError(arm)
        return states[source][d, v if arm == "same" else not v] - states[target][w, v]

    return torch.stack([edit(w, v) for w, v in keys])


def shift(z, mapping, arm, offset):
    dx = expand(z, mapping)
    if arm == "random":
        rng = torch.Generator(device=dx.device).manual_seed(30 + offset)
        dx = random_shift(dx, rng)
    return dx.repeat_interleave(len(QUERIES), dim=0)


def paired(local, cross, metric="strict"):
    """Local minus transfer, same eligible recipients, all reciprocal clusters."""
    fields = [
        "render_id",
        "world_id",
        "donor",
        "visible",
        "prompt_checksum",
        "clean",
        "gold",
        "cf_gold",
    ]
    if not local[fields].equals(cross[fields]):
        raise ValueError("Changed recipient, donor, or prompt")
    eligible = local.valid & cross.valid
    block = local[["world_id", "donor"]].min(axis=1)
    events = pd.DataFrame(
        {
            "n": eligible,
            "within": eligible & local[metric],
            "cross": eligible & cross[metric],
        }
    )
    counts = events.groupby(block).sum().to_numpy()
    den, a, b = counts.sum(axis=0)
    if not den:
        raise ValueError("No jointly eligible cases")
    draws = np.random.default_rng(30).integers(len(counts), size=(5000, len(counts)))
    sample = counts[draws].sum(axis=1)
    n, x, y = sample[sample[:, 0] > 0].T
    lo, hi, upper = np.quantile((x - y) / n, [0.025, 0.975, 0.95])
    return {
        "metric": metric,
        "n": den,
        "within": a,
        "cross": b,
        "clusters": len(counts),
        "gap": (a - b) / den,
        "lo": lo,
        "hi": hi,
        "upper95": upper,
    }


def analyze(rows, trial, source, target, arm):
    if len(rows) != 448 or summarize(rows) != trial:
        raise ValueError("Incomplete panel")
    g, controls = observer_frame(rows)
    g["stable"] = g.pred.eq(g.clean)
    g["selective"] = g.strict & g.joint
    if arm == "identity" and any(r["clean_logits"] != r["logits"] for r in rows):
        raise ValueError("Identity changed logits")
    info = {
        "source": source,
        "target": target,
        "arm": arm,
        "n": len(g),
        "eligible": g.valid.sum(),
        "hits": g.win.sum(),
        "strict": g.strict.sum(),
        "strict_iia": g.strict.sum() / g.valid.sum(),
        "selective": g.selective.sum(),
        "observer_stable": g.stable.sum(),
        "mean_norm": g.patch_norm.mean(),
        "donor_copy": trial["copy"] if arm in ("opposite", "contrast") else None,
    }
    for seen, name in [(True, "seen"), (False, "missed")]:
        mask = g.valid & g.visible.eq(seen)
        info[name + "_eligible"] = mask.sum()
        info[name + "_strict"] = (mask & g.strict).sum()
    for q, c in controls.groupby("query"):
        info[q + "_stable"] = c.pred.eq(c.clean).sum()
        info[q + "_correct"] = c.pred.eq(c.gold).sum()
    return info, g


def inputs(args, cfg):
    scales, _, expected, _ = load(args, cfg)
    parent = json.loads((args.components / "manifest.json").read_text())
    status = json.loads((args.components / "status.json").read_text())
    records = replay_challenge(args.calibration)
    fits = {l: training_panel(30, l, ["observer"]) for l in LANGS}
    prior = parent["inputs"]
    if (
        set(scales) != set(LANGS)
        or not status["complete"]
        or digest(parent) != status["manifest"]
        or prior["dev"] != digest(records)
        or cfg != parent["config"]
        or any(
            prior["bases"][l] != fingerprint(args.bases / l / "basis.pt") for l in LANGS
        )
    ):
        raise ValueError("Unverified development panel or bases")
    matches = records[1]
    if (
        len(matches) != 56
        or any(w == d or matches[d] != w for w, d in matches.items())
        or any(
            len(f[1]) != 64 or set(matches).intersection(f[1]) for f in fits.values()
        )
    ):
        raise ValueError("Unexpected panel overlap or pairing")
    path = args.components / "consensus.pt"
    lines = torch.load(path, weights_only=True, map_location="cpu")
    torch.testing.assert_close(lines, expected)
    info = {
        "fits": {l: digest(f) for l, f in fits.items()},
        "dev": digest(records),
        "parent": status["manifest"],
        "consensus": fingerprint(path),
        "plan": [list(x) for x in PLAN],
        "gain": 1,
        "fixed": "mean over 3 languages x 64 seed-30 fit worlds of seen minus missed",
    }
    return info, lines, fits, records


def project_panel(task, tok, lang, mapping):
    verify_sites(task, tok, lang)
    keys = [(w, v) for w in task.matches for v in (False, True)]
    x = torch.stack([task.vectors[k] for k in keys])
    return coordinates(x, mapping).reshape(-1, 2, 4)


@torch.no_grad()
def main():
    parser = options()
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration"))
    parser.add_argument("--components", type=Path, default=Path("runs/components"))
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    info, lines, fits, dev = inputs(args, cfg)
    if args.cpu_check:
        print(json.dumps(info))
        return
    sources = [
        Path(__file__).with_name(p)
        for p in (
            "common_donor.py",
            "component_study.py",
            "transport.py",
            "transport_report.py",
            "calibration.py",
        )
    ]
    status = start(args, cfg, sources, info)
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    begin = clock()
    torch.cuda.reset_peak_memory_stats()
    layer = net.model.layers[LAYER]
    hooks = tuple(layer._forward_hooks)
    maps = {l: chart(lines.to(net.device), l) for l in LANGS}
    fit_values = {}
    tokens = 0
    for l in LANGS:
        task = Assay(net, tok, fits[l], l, ["observer"])
        fit_values[l] = project_panel(task, tok, l, maps[l]).cpu()
        tokens += sum(r["tokens"] for r in task.data.values())
    fixed = pooled(fit_values).to(net.device)
    print("Fixed vector", fixed.tolist(), flush=True)
    tasks = {l: Assay(net, tok, dev, l, QUERIES) for l in LANGS}
    values = {l: project_panel(tasks[l], tok, l, maps[l]) for l in LANGS}
    keys = [(w, v) for w in dev[1] for v in (False, True)]
    states = {
        l: dict(zip(keys, x.flatten(0, 1), strict=True)) for l, x in values.items()
    }
    snapshot = {
        "fixed": fixed.cpu(),
        "fit": fit_values,
        "fit_ids": {l: list(f[1]) for l, f in fits.items()},
        "dev": {l: x.cpu() for l, x in values.items()},
        "dev_ids": list(dev[1]),
        "matches": dev[1],
    }
    path = args.out / "coordinates.pt"
    if path.exists():
        torch.testing.assert_close(
            torch.load(path, weights_only=True, map_location="cpu"),
            snapshot,
            rtol=0,
            atol=0,
        )
    else:
        atomic(path, snapshot)
    counts = {l: sum(r["tokens"] for r in t.data.values()) for l, t in tasks.items()}
    tokens += sum(counts.values())
    table, gaps, local = [], [], {}
    folder = args.out / "predictions"
    for src, tgt, arm in PLAN:
        name = f"{src}-{tgt}-{arm}"
        z = delta(arm, states, src, tgt, dev[1], keys, fixed)

        def patch(batch, i, z=z, m=maps[tgt], arm=arm):
            if [(w, v) for w, v, q in batch if q == "observer"] != keys[
                i // 4 : (i + len(batch)) // 4
            ]:
                raise ValueError("Unexpected query order")
            return shift(z[i // 4 : (i + len(batch)) // 4], m, arm, i)

        trial = evaluate(tasks[tgt], tgt, folder, name, patch, donor=tasks[src])
        if tuple(layer._forward_hooks) != hooks:
            raise RuntimeError("Leaked hooks")
        report, frame = analyze(
            read(folder, f"{name}_[0-9]*.json"), trial, src, tgt, arm
        )
        table.append(report)
        if src == tgt:
            local[tgt, arm] = frame
        else:
            for metric in ["stable"] if arm == "same" else ["strict", "selective"]:
                gaps.append(
                    dict(
                        source=src,
                        target=tgt,
                        arm=arm,
                        **paired(local[tgt, arm], frame, metric),
                    )
                )
            atomic(args.out / "gaps.csv", pd.DataFrame(gaps).to_csv(index=False))
        status["results"][name] = trial
        tokens += counts[tgt]
        atomic(args.out / "summary.csv", pd.DataFrame(table).to_csv(index=False))
        save(args.out / "status.json", status)
        print(
            name,
            report["strict"],
            "/",
            trial["eligible"],
            trial["preserved"],
            flush=True,
        )
    status["complete"] = True
    if not args.resume:
        status["profile"] = profile(begin, tokens)
    save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
