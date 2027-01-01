"""Recount from raw scores and simulator answers, ignoring saved accuracy flags."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from prompt_screen import LANGS, development


def recount(path):
    records = [
        r
        for p in sorted((path / "screen").glob("*.json"))
        for r in json.loads(p.read_text())
    ]
    assert len(records) == json.loads((path / "status.json").read_text())["prompts"]
    arms = sorted({r["template"] for r in records})
    worlds = {w["world_id"]: w for w in development(73 if len(arms) == 2 else 74)}
    data = {}
    for r in records:
        w = worlds[r["world_id"]]
        v, q = r["visible"], r["query"]
        answer = w["variants"][str(int(v))]["answers"][q]
        j = w["choice_order"].index(answer)
        assert w["codes"][j] == r["gold"]
        key = (r["language"], r["template"], w["world_id"], q, v)
        assert key not in data
        data[key] = (
            int(np.argmax(r["logits"])) == j,
            r["top"] == r["code_ids"][j],
            r["top"] in r["code_ids"],
        )
    for w in worlds.values():
        a, b = [w["variants"][v]["answers"] for v in ("0", "1")]
        assert a["observer"] != b["observer"] and a["physical"] == b["physical"]
    n = len(worlds)
    assert len(data) == len(LANGS) * len(arms) * n * 4
    indices = np.random.default_rng(73).integers(n, size=(10000, n))
    out = []
    for lang in LANGS:

        def matrix(arm, q, lang=lang):
            return np.array(
                [[data[lang, arm, w, q, v] for v in (False, True)] for w in worlds]
            )

        base = matrix("original", "observer")[:, :, 0].all(1)
        reminder = matrix("local" if "local" in arms else "reminder", "observer")[
            :, :, 0
        ].all(1)
        for arm in arms:
            obs = matrix(arm, "observer")
            phy = matrix(arm, "physical")[:, :, 0]
            both = obs[:, :, 0].all(1)
            diff = both.astype(int) - base
            lo, hi = np.percentile(diff[indices].mean(1) * 100, [2.5, 97.5])
            out.append(
                {
                    "language": lang,
                    "arm": arm,
                    "changed": n,
                    "both": both.sum(),
                    "missed": obs[:, 0, 0].sum(),
                    "seen": obs[:, 1, 0].sum(),
                    "observer": obs[:, :, 0].sum(),
                    "physical": phy.sum(),
                    "physical_both": phy.all(1).sum(),
                    "answers": 2 * n,
                    "observer_top_correct": obs[:, :, 1].sum(),
                    "observer_top_valid": obs[:, :, 2].sum(),
                    "gained_vs_reminder": (both & ~reminder).sum(),
                    "lost_vs_reminder": (~both & reminder).sum(),
                    "gained": (diff == 1).sum(),
                    "lost": (diff == -1).sum(),
                    "delta_pp": 100 * diff.mean(),
                    "low": lo,
                    "high": hi,
                    "gate": both.mean() >= 0.75
                    and obs[:, :, 0].mean() >= 0.8
                    and phy.mean() >= 0.8,
                }
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    print(recount(Path(sys.argv[1])).to_csv(index=False, float_format="%.1f"), end="")
