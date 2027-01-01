"""Recount the archive comparison from individual predictions and original histories."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_prior import audit
from shared_computation.handoff_prompts import records


def recount(folder, archive):
    assert audit(archive) == json.loads((folder / "audit.json").read_text())
    inputs = {r["render_id"]: r for r in records(archive)}
    groups = json.loads((folder / "manifest.json").read_text())["groups"]
    data = []
    for path in sorted(folder.glob("batch-*.json")):
        for r in json.loads(path.read_text()):
            original = inputs.pop(r["render_id"])
            assert all(r[k] == v for k, v in original.items())
            pred = r["boxes"][int(np.argmax(r["logits"]))]
            assert pred == r["pred"] and r["free"] == (
                r["top"] in groups[r["lang"]][r["gold"]]
            )
            data.append(
                dict(
                    **r,
                    correct=pred == r["gold"],
                    tie=r["logits"].count(max(r["logits"])) > 1,
                )
            )
    assert not inputs and len(data) == 6912
    table = pd.DataFrame(data)
    scores = []
    diffs = []
    for lang, t in table.groupby("lang"):
        pairs = {}
        for (shots, repeat), g in t.groupby(["shots", "repeat"]):
            obs = g[g.role == "observer"]
            phys = g[g.role == "W"]

            def wide(key, obs=obs):
                return obs.pivot(
                    index="world_id", columns="visible", values=key
                ).sort_index()

            ok = wide("correct")
            changed = wide("gold").nunique(axis=1) == 2
            hand = wide("handoff").all(axis=1)
            assert (
                len(ok) == 96
                and changed.sum() == 85
                and hand.sum() == 55
                and changed[hand].all()
            )
            assert phys.groupby("world_id").gold.nunique().eq(1).all()
            both = ok.all(axis=1)
            pairs[shots, repeat] = both
            scores.append(
                {
                    "lang": lang,
                    "shots": shots,
                    "repeat": repeat,
                    "handoff": both[hand].sum(),
                    "hand_missed": ok.loc[hand, 0].sum(),
                    "hand_seen": ok.loc[hand, 1].sum(),
                    "changed": both[changed].sum(),
                    "all96": both.sum(),
                    "missed85": ok.loc[changed, 0].sum(),
                    "seen85": ok.loc[changed, 1].sum(),
                    "observer192": obs.correct.sum(),
                    "physical192": phys.correct.sum(),
                    "free_obs": obs.free.sum(),
                    "free_phys": phys.free.sum(),
                    "outside_obs": obs.outside.mean(),
                    "outside_phys": phys.outside.mean(),
                    "ties_obs": obs.tie.sum(),
                    "ties_phys": phys.tie.sum(),
                    "archive_agreement384": (g.pred == g.archived).sum(),
                    "gate": both[changed].sum() >= 64
                    and min(obs.correct.sum(), phys.correct.sum()) >= 154,
                }
            )
        for key, both in pairs.items():
            refs = {(0, 0), (0, key[1]), (key[0], 0)}
            if key[0] == 4:
                refs.add((2, key[1]))
            for ref in sorted(refs - {key}):
                for name, mask in [("changed", changed), ("handoff", hand)]:
                    d = (both.astype(int) - pairs[ref].astype(int))[mask].to_numpy()
                    draws = np.random.default_rng(30).choice(d, (10000, len(d))).mean(1)
                    lo, hi = np.quantile(draws, [0.025, 0.975])
                    diffs.append(
                        {
                            "lang": lang,
                            "panel": name,
                            "n": len(d),
                            "shots": key[0],
                            "repeat": key[1],
                            "base_shots": ref[0],
                            "base_repeat": ref[1],
                            "gained": (d > 0).sum(),
                            "lost": (d < 0).sum(),
                            "delta": d.mean(),
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    return pd.DataFrame(scores), pd.DataFrame(diffs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    scores, diffs = recount(args.folder, args.archive)
    scores.to_csv(args.folder / "scores.csv", index=False)
    diffs.to_csv(args.folder / "changes.csv", index=False)
    print(scores.to_string(index=False))
