"""Audit the preference intervention from its raw features and choice logits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shared_computation.cli import digest


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu").float().numpy()


def flat(records):
    return [r for p in sorted(records) for r in read(p)]


def geometry(folder, lang):
    lines = load("runs/components/consensus.pt")
    if lang == "fr":
        lines = lines[[0, 1, 2, 2, 3]]
        lines[2:4] /= np.sqrt(2)

    def project(x):
        y = (x * lines).sum(-1)
        if lang == "fr":
            y = np.stack([y[..., 0], y[..., 1], y[..., 2] + y[..., 3], y[..., 4]], -1)
        return y

    fixed = torch.load(
        "runs/common-donor/coordinates.pt", map_location="cpu", weights_only=True
    )["fixed"].numpy()
    results = []

    def add(name, p, a):
        p, a = p.astype(float).ravel(), a.astype(float).ravel()
        n, m = np.linalg.norm(p), np.linalg.norm(a)
        results.append(
            {
                "language": lang,
                "space": name,
                "preference": n,
                "seeing": m,
                "ratio": n / m,
                "cosine": p @ a / n / m,
                "projection": p @ a / m**2,
            }
        )

    def diff(rows, x):
        view = {
            (r["world_id"], r["form"], r["positive"], r["visible"]): v
            for r, v in zip(rows, x, strict=True)
        }
        ids = sorted({w for w, *_ in view})
        assert len(view) == 784 and len(ids) == 56
        a = np.mean(
            [
                view[w, "original", None, True] - view[w, "original", None, False]
                for w in ids
            ],
            0,
        )
        p = np.mean(
            [
                view[w, "after", True, v] - view[w, "after", False, v]
                for w in ids
                for v in (False, True)
            ],
            0,
        )
        return p, a

    for label, src in (
        ("original", "polarity-v1"),
        ("corrected", "polarity-corrected-v2"),
    ):
        rows = flat(Path("runs", src).glob(f"{lang}-*.json"))
        z = np.array([r["z"] for r in rows])
        p, a = diff(rows, z)
        add(label + "_fixed", p, fixed)
        add(label + "_four", p, a)
    x = load(folder / f"{lang}-replay.pt")
    e = project(x) - z
    print(
        lang,
        "replay relative L2",
        np.linalg.norm(e) / np.linalg.norm(z),
        "max",
        abs(e).max(),
    )
    p, a = diff(rows, x)
    add("replay_full", p, a)
    add("replay_four", project(p), project(a))
    add("replay_fixed", project(p), fixed)
    v = torch.load(folder / f"{lang}-vectors.pt", map_location="cpu", weights_only=True)
    fit = torch.load(folder / f"{lang}-fit.pt", map_location="cpu", weights_only=True)
    for k, data in fit.items():
        d = data.float().numpy()
        np.testing.assert_allclose((d[1::2] - d[::2]).mean(0), v[k].numpy(), atol=1e-5)
    p, a = v["preference"].numpy(), v["seeing"].numpy()
    add("fit_full", p, a)
    add("fit_four", project(p), project(a))
    add("fit_predicate", p[0], a[0])
    add("fit_punctuation", p[-1], a[-1])
    for arm in ["matched", "random", "reverse", "orthogonal"]:
        np.testing.assert_allclose(v[arm].norm(), np.linalg.norm(a), rtol=1e-5)
    np.testing.assert_allclose(
        v["matched4"].norm(), np.linalg.norm(project(a)), rtol=1e-5
    )
    assert abs((v["orthogonal"] * v["seeing"]).sum()) < 0.01
    for key in ["seeing", "preference"]:
        np.testing.assert_allclose(
            project(v[key + "4"].numpy()), project(v[key].numpy()), atol=0.001
        )
    return results, v


def review(folder, lang, dev, vectors):
    src = flat(folder.glob(f"{lang}-??.json"))
    assert len(src) == 6720 and len({(r["render_id"], r["arm"]) for r in src}) == len(
        src
    )
    prior = {
        r["render_id"]: r
        for r in flat(Path("runs/qwen-ablation-v1").glob(f"{lang}-??.json"))
        if r["arm"] == "clean"
    }
    data = {r["render_id"]: r for r in dev}
    clean = {r["render_id"]: r for r in src if r["arm"] == "clean"}
    assert data.keys() == prior.keys() == clean.keys() and len(clean) == 672
    print(
        lang,
        "clean choice changes vs earlier run",
        sum(clean[k]["pred"] != prior[k]["pred"] for k in clean),
    )
    gold = {(r["world_id"], r["visible"], r["query"]): r["gold"] for r in dev}
    counts = []
    for r in src:
        k = r["render_id"]
        d, c = data[k], clean[k]
        w, q, t = d["world_id"], d["query"], d["visible"]
        options = d["codes"]
        i = options.index(d["gold"])
        j = options.index(gold[w, not t, q])
        assert (i != j) == (q in ("observer", "preference", "visibility"))
        x = np.array(r["logits"])
        old = np.array(c["logits"])
        assert options[x.argmax()] == r["pred"] and options[old.argmax()] == c["pred"]
        assert x[i] - np.delete(x, i).max() == r["margin"]
        ok = old[i] > np.delete(old, i).max()
        assert ok == (c["margin"] > 0)
        hit = x[j] > np.delete(x, j).max()
        counts.append(
            {
                "arm": r["arm"],
                "cluster": d["cluster"],
                "world": w,
                "visible": t,
                "query": q,
                "eligible": ok,
                "stable": x.argmax() == old.argmax(),
                "clean": ok,
                "correct": r["margin"] > 0,
                "opposite": hit,
                "win": hit and ok,
                "tie": sum(x == x.max()) > 1,
                "norm": r["norm"],
                "shift": (x[j] - x[i]) - (old[j] - old[i]),
            }
        )
    frame = pd.DataFrame(counts)
    samples = np.random.default_rng(30).integers(0, 28, size=(5000, 28))
    out = []
    for arm, g in frame.groupby("arm"):
        stable = g.pivot(index=["world", "visible"], columns="query", values="stable")
        keep = stable[["mover", "physical", "unrelated"]].all(axis=1)
        obs = g[g["query"] == "observer"].set_index(["world", "visible"]).sort_index()
        assert len(obs) == 112 and obs.cluster.nunique() == 28
        obs["joint"] = obs.win & keep
        block = obs.groupby("cluster")[["eligible", "win", "joint"]].sum().to_numpy()
        n, t, j = block[samples].sum(1).T
        lo, hi = np.quantile(t / n, [0.025, 0.975])
        jlo, jhi = np.quantile(j / n, [0.025, 0.975])
        summary = {
            "language": lang,
            "arm": arm,
            "pairs": 56,
            "clean_pairs": obs.clean.groupby(level=0).all().sum(),
            "eligible": obs.eligible.sum(),
            "strict": obs.win.sum(),
            "lo": lo,
            "hi": hi,
            "joint": obs.joint.sum(),
            "jlo": jlo,
            "jhi": jhi,
            "unconditional": obs.opposite.sum(),
            "n": len(obs),
            "ties": (obs.tie & obs.eligible).sum(),
            "requested": float(vectors[arm].norm()),
            "actual": obs.norm.mean(),
            "mean_logit_shift": obs["shift"].mean(),
        }
        for t, label in [(False, "add"), (True, "remove")]:
            sub = obs.xs(t, level=1)
            summary[label] = sub.win.sum()
            summary[label + "_n"] = sub.eligible.sum()
        for q, h in g.groupby("query"):
            summary[q + "_stable"] = h.stable.sum()
            summary[q + "_correct"] = h.correct.sum()
            if q in ("visibility", "preference"):
                summary[q + "_hits"] = h.win.sum()
                summary[q + "_n"] = h.eligible.sum()
        assert (
            summary["actual"] == 0
            if arm == "clean"
            else abs(summary["actual"] / summary["requested"] - 1) < 0.05
        )
        out.append(summary)
    diffs = []
    table = (
        frame[frame["query"] == "observer"]
        .groupby(["cluster", "arm"])
        .win.sum()
        .unstack()
    )
    for a, b in [
        ("seeing", "preference"),
        ("seeing", "matched"),
        ("matched", "random"),
        ("matched", "orthogonal"),
        ("matched4", "matched"),
        ("seeing4", "matched4"),
    ]:
        d = (table[a] - table[b]).to_numpy()
        lo, hi = np.quantile(d[samples].sum(1) / n, [0.025, 0.975])
        diffs.append(
            {
                "language": lang,
                "first": a,
                "second": b,
                "net": d.sum(),
                "eligible": obs.eligible.sum(),
                "lo": lo,
                "hi": hi,
            }
        )
    return out, diffs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geometry", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    if not args.geometry:
        status = read(folder / "status.json")
        assert (
            status["complete"]
            and status["rows"] == 20160
            and status["manifest"] == digest(read(folder / "manifest.json"))
        )
    panels = read(folder / "panels.json")
    assert digest(panels["dev"]) == read(folder / "manifest.json")["dev"]
    results, angles, diffs = [], [], []
    for lang in ("en", "fr", "zh"):
        g, v = geometry(folder, lang)
        angles.extend(g)
        if not args.geometry:
            r, d = review(folder, lang, panels["dev"][lang], v)
            results.extend(r)
            diffs.extend(d)
    args.out.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(angles)
    df.to_csv(args.out / "geometry.csv", index=False)
    print(df.round(4).to_string(index=False))
    if results:
        df = pd.DataFrame(results)
        df.to_csv(args.out / "causal.csv", index=False)
        pd.DataFrame(diffs).to_csv(args.out / "paired.csv", index=False)
        print(
            df[
                [
                    "language",
                    "arm",
                    "eligible",
                    "strict",
                    "joint",
                    "add",
                    "remove",
                    "ties",
                    "preference_hits",
                    "preference_n",
                ]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
