"""Orthogonal decomposition of frozen Qwen one-move interventions at block 20.

A consensus line at each semantic position maximizes mean squared overlap with
the language-specific unit directions. The French noun contributes two rows,
each with half weight. No paired activations or outcomes enter this fit.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from calibration import (
    evaluate,
    fingerprint,
    load_basis,
    options,
    replay_challenge,
    start,
    summarize,
)
from transport import load_gate, projection, verify_sites
from transport_report import read

from shared_computation import model
from shared_computation.cache import atomic, save
from shared_computation.cli import digest
from shared_computation.patch import random_shift
from shared_computation.pilot import clock, profile
from shared_computation.selective import LAYER, QUERIES, Assay, project

SITES = ("cue", "demonstrative", "noun", "punctuation")
LANGS = ("en", "fr", "zh")
ARMS = (
    "identity",
    "full",
    "shared",
    "residual",
    "shared_matched",
    "residual_matched",
    "random",
)


def consensus(bases):
    """SVD of weighted row stacks avoids dense hidden-by-hidden projectors."""
    if set(bases) != set(LANGS):
        raise ValueError("Need three sets of fitted directions")
    mixes = {l: projection(bases[l], l)[1].double() for l in LANGS}
    vectors = []
    info = {}
    for i, site in enumerate(SITES):
        rows = []
        for l in LANGS:
            weight = mixes[l][:, i]
            rows.append(
                F.normalize(bases[l][weight > 0].double(), dim=1)
                * weight[weight > 0, None]
            )
        x = torch.cat(rows) / 3**0.5
        _, s, vt = torch.linalg.svd(x, full_matrices=False)
        if s[0] - s[1] < 1e-8:
            raise ValueError(f"No unique consensus at {site}")
        line = vt[0]
        if (line @ rows[0][0]) < 0:
            line = -line
        vectors.append(line)
        info[site] = {
            "overlap_squared": {
                lang: float((r @ line).square().sum())
                for lang, r in zip(LANGS, rows, strict=True)
            },
            "mean_overlap_squared": float(s[0].square()),
            "eigenvalues": s.square().tolist(),
            "exact_at_tolerance": bool((s[1:] <= 1e-6 * s[0]).all()),
        }
    return torch.stack(vectors).float(), info


def decompose(full, lines, mixing):
    """Project the *edit*, retaining the original French subtoken difference."""
    aligned = torch.einsum("bth,ts->bsh", full, mixing)
    shared = torch.einsum("bsh,ts->bth", project(aligned, lines), mixing)
    return shared, full - shared


def norm(x):
    return x.flatten(1).norm(dim=1)


def components(full, lines, mixing, seed):
    shared, residual = decompose(full, lines, mixing)
    target = norm(full)
    for part in (shared, residual):
        if (norm(part) < 1e-7 * target).any() or (target <= 0).any():
            raise ValueError("Cannot amplify zero-length component")
    torch.testing.assert_close(shared + residual, full, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        norm(shared) ** 2 + norm(residual) ** 2, target**2, atol=1e-5, rtol=5e-6
    )

    def matched(x):
        return x * (target / norm(x))[:, None, None]

    result = {
        "identity": torch.zeros_like(full),
        "full": full,
        "shared": shared,
        "residual": residual,
        "shared_matched": matched(shared),
        "residual_matched": matched(residual),
        "random": random_shift(
            full, torch.Generator(device=full.device).manual_seed(seed)
        ),
    }
    for arm in ("shared_matched", "residual_matched", "random"):
        torch.testing.assert_close(norm(result[arm]), target, rtol=5e-6, atol=1e-5)
    return result


def interval(df):
    """Paired bootstrap over all reciprocal clusters, retaining zero-eligible clusters."""
    cluster = df[["world_id", "donor"]].min(axis=1)
    blocks = (
        df.groupby(cluster)[["valid", "win", "full", "joint"]]
        .sum()
        .to_numpy(dtype=float)
    )
    draws = np.random.default_rng(30).integers(len(blocks), size=(5000, len(blocks)))
    counts = blocks[draws].sum(axis=1)
    n, a, b, c = counts[counts[:, 0] > 0].T
    if not len(n):
        raise ValueError("No eligible edits")
    out = {"clusters": len(blocks)}
    denom, hits, ref, joint = blocks.sum(axis=0)
    for key, v, y in [
        ("iia", hits / denom, a / n),
        ("minus_full", (hits - ref) / denom, (a - b) / n),
        ("joint", joint / denom, c / n),
    ]:
        out[key] = float(v)
        out[key + "_lo"], out[key + "_hi"] = np.quantile(y, [0.025, 0.975])
    return out


def observer_frame(rows):
    df = pd.DataFrame(rows)
    if df.render_id.duplicated().any():
        raise ValueError("Duplicate prompt")
    target = (
        df[df["query"] == "observer"]
        .copy()
        .sort_values("render_id")
        .reset_index(drop=True)
    )
    target["valid"] = target.donor_ok & target.clean.eq(target.gold)
    target["win"] = target.valid & target.pred.eq(target.cf_gold)

    def strict(r):
        i = r.codes.index(r.cf_gold)
        return r.logits[i] > max(r.logits[:i] + r.logits[i + 1 :])

    target["strict"] = target.valid & target.apply(strict, axis=1)
    controls = df[df["query"] != "observer"]
    unchanged = (
        controls.pred.eq(controls.clean)
        .groupby([controls.world_id, controls.visible])
        .all()
    )
    target["joint"] = (
        target.win
        & unchanged.loc[
            list(zip(target.world_id, target.visible, strict=True))
        ].to_numpy()
    )
    return target, controls


def analyze(folder, reference, lang, scale, arms):
    archive = read(reference, f"scale{scale}_*.json")
    parent = {r["render_id"]: r for r in archive}
    if len(parent) != 448:
        raise ValueError("Incomplete prior calibration")
    full = read(folder, "full_*.json")
    full_target, _ = observer_frame(full)
    table = []
    for arm in ARMS:
        rows = read(folder, f"{arm}_[0-9]*.json")
        if len(rows) != 448 or summarize(rows) != arms[arm]:
            raise ValueError(f"Bad shards in {arm}")
        for r in rows:
            ref = parent[r["render_id"]]
            if any(
                r[k] != ref[k]
                for k in (
                    "world_id",
                    "visible",
                    "query",
                    "prompt_checksum",
                    "donor",
                    "cf_gold",
                    "gold",
                    "codes",
                )
            ):
                raise ValueError("Wrong calibration reference")
            if arm == "identity" and r["logits"] != r["clean_logits"]:
                raise ValueError("No-op failed")
        g, c = observer_frame(rows)
        if not g[["valid", "clean", "render_id"]].equals(
            full_target[["valid", "clean", "render_id"]]
        ):
            raise ValueError("Inconsistent eligibility")
        g["full"] = full_target.win
        s = arms[arm]
        info = {
            "language": lang,
            "scale": scale,
            "arm": arm,
            "changed": s["n"],
            "eligible": s["eligible"],
            "hits": s["hits"],
            "strict": g.strict.sum(),
            "all_hits": s["all_hits"],
            "donor_copy": s["copy"],
            "add_hits": s["missed"][0],
            "add_n": s["missed"][1],
            "remove_hits": s["seen"][0],
            "remove_n": s["seen"][1],
            "joint_hits": g.joint.sum(),
            "mean_norm": g.patch_norm.mean(),
            "energy_fraction": ((g.patch_norm / full_target.patch_norm) ** 2).mean(),
            "mean_eligible_margin_gain": g.loc[g.valid, "margin_shift"].mean(),
            "prior_clean_agreement": sum(
                r["clean"] == parent[r["render_id"]]["clean"] for r in rows
            ),
            "prior_full_agreement": sum(
                r["pred"] == parent[r["render_id"]]["pred"] for r in rows
            ),
            "outside": g.outside.mean(),
            **interval(g),
        }
        for q, sub in c.groupby("query"):
            info[q + "_stable"] = sub.pred.eq(sub.clean).sum()
            info[q + "_correct"] = sub.pred.eq(sub.gold).sum()
            info[q + "_spoiled"] = (
                sub.pred.ne(sub.gold) & sub.clean.eq(sub.gold)
            ).sum()
        table.append(info)
    return table


def load(args, cfg):
    scales = load_gate(args.calibration, args.bases)
    bases = {l: load_basis(args.bases, l, cfg) for l in LANGS}
    lines, geometry = consensus(bases)
    return scales, bases, lines, geometry


@torch.no_grad()
def main():
    parser = options()
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration"))
    parser.add_argument(
        "--cpu-check",
        action="store_true",
        help="Verify all fits and print geometry without writing a run",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    scales, bases, lines, geometry = load(args, cfg)
    if set(scales) != set(LANGS):
        raise ValueError("Incomplete calibration")
    if args.cpu_check:
        print(json.dumps(geometry, indent=2))
        return
    records = replay_challenge(args.calibration)
    info = {
        "dev": digest(records),
        "calibration": fingerprint(args.calibration / "status.json"),
        "scales": scales,
        "arms": list(ARMS),
        "bases": {l: fingerprint(args.bases / l / "basis.pt") for l in LANGS},
    }
    sources = [
        Path(__file__).with_name(p)
        for p in (
            "component_study.py",
            "transport.py",
            "transport_report.py",
            "calibration.py",
        )
    ]
    status = start(args, cfg, sources, info)
    status["reason"] = (
        "Exploratory decomposition on seed-31 development data with frozen calibrated coefficients."
    )
    save(args.out / "geometry.json", geometry)
    atomic(args.out / "consensus.pt", lines)
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    table = []
    for lang in LANGS:
        torch.cuda.reset_peak_memory_stats()
        start_time = clock()
        task = Assay(net, tok, records, lang, QUERIES)
        verify_sites(task, tok, lang)
        folder = args.out / lang
        layer = net.model.layers[LAYER]
        original = tuple(layer._forward_hooks)
        basis, mixing = projection(bases[lang].to(net.device), lang)
        patches = {}
        for i in range(0, len(task.keys), 32):
            keys = task.keys[i : i + 32]
            dx = scales[lang] * project(task.delta(keys[::4]), basis)
            patches[i] = components(dx, lines.to(net.device), mixing, 30 + i)
        trials = {}
        for arm in ARMS:

            def shift(keys, i, arm=arm, patches=patches):
                return patches[i][arm].repeat_interleave(4, dim=0)

            trials[arm] = evaluate(task, lang, folder, arm, shift)
            if tuple(layer._forward_hooks) != original:
                raise RuntimeError("Leaked hooks")
            print(
                lang,
                arm,
                trials[arm]["hits"],
                trials[arm]["eligible"],
                trials[arm]["preserved"],
                flush=True,
            )
        n_tokens = sum(r["tokens"] for r in task.data.values()) * (1 + len(ARMS))
        status["results"][lang] = {
            "arms": trials,
            "profile": profile(start_time, n_tokens),
        }
        table += analyze(
            folder, args.calibration / lang / "fresh", lang, scales[lang], trials
        )
        atomic(args.out / "summary.csv", pd.DataFrame(table).to_csv(index=False))
        save(args.out / "status.json", status)
    status["complete"] = True
    save(args.out / "status.json", status)


if __name__ == "__main__":
    main()
