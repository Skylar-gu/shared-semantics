"""Recount answer margins and cluster by the original world ID across ages."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def readouts(folder):
    if (folder / "readout.json").exists():
        data = json.loads((folder / "readout.json").read_text())
        assert len(data) == 1152 and len({r["render_id"] for r in data}) == 1152
        scores = {}
        for r in data:
            lang, template, seen = r["render_id"].split("-")[-3:]
            if template == "explicit":
                assert r["gold"][0] == int(seen)
                for k, v, w in zip(r["labels"], r["gold"], r["pred"], strict=True):
                    scores[lang, k] = scores.get((lang, k), 0) + int(v == w)
        return scores
    table = pd.read_parquet(folder / "probe_metrics.parquet")
    return {
        (r.target, r.label): round(192 * r.accuracy)
        for r in table.itertuples()
        if r.method == "activation" and r.layer == 15 and r.template == "explicit"
    }


def recount(folders):
    identities = None
    summaries = []
    pairs = []
    for folder in folders:
        meta = json.loads((folder / "manifest.json").read_text())
        age = {"early": 210, "apertus": 15000}.get(
            meta["checkpoint"], meta["checkpoint"]
        )
        identity = {k: meta[k] for k in ("stories", "questions")}
        rows = [
            r
            for p in sorted((folder / "answers").glob("*.json"))
            for r in json.loads(p.read_text())
        ]
        assert len(rows) == len({r["render_id"] for r in rows}) == 5184
        identity.update(
            {r["render_id"]: (r["text"], r["gold"], r["code_ids"]) for r in rows}
        )
        if identities is None:
            identities = identity
        assert identity == identities
        probes = readouts(folder)
        for r in rows:
            loc = r["physical"]
            if r["query"] == "observer" and not r["visible"]:
                loc = 1 - loc
            assert r["codes"][loc] == r["gold"]
            margin = r["logits"][loc] - r["logits"][1 - loc]
            assert r["margin"] == margin and r["correct"] == (
                r["codes"][np.argmax(r["logits"])] == r["gold"]
            )
        table = pd.DataFrame(rows)
        old = pd.read_csv(folder / "behavior.csv").set_index(
            ["language", "condition", "query"]
        )
        for (lang, form, q), g in table.groupby(["language", "template", "query"]):
            ok = g.pivot(index="world_id", columns="visible", values="correct")
            strict = g.pivot(index="world_id", columns="visible", values="margin") > 0
            both = ok.all(axis=1)
            assert ok.shape == (96, 2) and g.gold.nunique() == 2 and len(g) == 192
            assert (
                g.groupby("world_id")
                .gold.nunique()
                .eq(2 if q == "observer" else 1)
                .all()
            )
            assert (
                old.loc[(lang, form, q), "both"] == both.sum()
                and old.loc[(lang, form, q), "correct"] == g.correct.sum()
            )
            lo, hi = np.quantile(
                np.random.default_rng(30).choice(both.to_numpy(), (5000, 96)).mean(1),
                [0.025, 0.975],
            )
            if q == "observer" and form == "explicit":
                pairs.append(both.rename((lang, int(age))))
            summary = {
                "age": int(age),
                "language": lang,
                "form": form,
                "query": q,
                "correct": g.correct.sum(),
                "both": both.sum(),
                "strict_both": strict.all(axis=1).sum(),
                "ties": g.margin.eq(0).sum(),
                "changed": 96 if q == "observer" else 0,
                "outside": g.outside.mean(),
                "unrestricted": g.top_correct.sum(),
                "lo": lo,
                "hi": hi,
            }
            if form == "explicit" and q == "observer":
                summary.update(
                    {k: probes[lang, k] for k in ("visible", "physical", "observer")}
                )
            summaries.append(summary)
    return pd.DataFrame(summaries).sort_values(
        ["age", "language", "form", "query"]
    ), pd.concat(pairs, axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scores, pairs = recount(args.folders)
    args.out.mkdir(exist_ok=False, parents=True)
    scores.to_csv(args.out / "box.csv", index=False)
    pairs.to_csv(args.out / "pairs.csv")
    print(scores.query("form=='explicit' and query=='observer'").to_string(index=False))
    changes = []
    for lang in ("en", "fr", "zh"):
        g = pairs[lang].sort_index(axis=1).astype(int)
        for i in range(1, len(g.columns)):
            d = (g.iloc[:, i] - g.iloc[:, i - 1]).to_numpy()
            low, high = np.quantile(
                np.random.default_rng(30).choice(d, (5000, len(d))).mean(1),
                [0.025, 0.975],
            )
            changes.append(
                {
                    "language": lang,
                    "start": g.columns[i - 1],
                    "end": g.columns[i],
                    "pairs": len(d),
                    "gained": (d > 0).sum(),
                    "lost": (d < 0).sum(),
                    "delta": d.mean(),
                    "low": low,
                    "high": high,
                }
            )
    pd.DataFrame(changes).to_csv(args.out / "box-changes.csv", index=False)
