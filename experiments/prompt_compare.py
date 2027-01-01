"""Audit the monolingual six-arm run and estimate paired, across-language effects."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from prompt_recount import recount
from prompt_screen import LANGS, MONOLINGUAL_CHAT, digest, panel

from shared_computation.prompt_panel import LINES

ARMS = ("original", "local", "letter", "word", "fewshot", "reverse")


def audit(path):
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["chat_template"] == MONOLINGUAL_CHAT
    rows = list(panel(True))
    assert digest(rows) == manifest["rows"]
    expected = {r["render_id"]: r for r in rows}
    assert len(rows) == len(expected)
    scores = []
    for shard in sorted((path / "screen").glob("*.json")):
        for r in json.loads(shard.read_text()):
            target = expected.pop(r["render_id"])
            for key in [
                "prompt_checksum",
                "gold",
                "codes",
                "examples",
                "world_id",
                "language",
                "query",
                "template",
                "visible",
            ]:
                assert target[key] == r[key]
            lang, arm = r["language"], r["template"]
            text = target["text"]
            assert lang == "en" or "Answer with" not in text
            assert len(r["examples"]) == (2 if arm in ("fewshot", "reverse") else 0)
            if arm != "original":
                assert text.endswith(LINES[lang][{"letter": 1, "word": 2}.get(arm, 0)])
            if r["examples"]:
                assert text.count(LINES[lang][0]) == 3
            if r["query"] == "observer":
                scores.append(
                    (r["world_id"], lang, arm, r["visible"], r["pred"] == r["gold"])
                )
    assert not expected
    df = pd.DataFrame(
        scores, columns=["world", "language", "arm", "visible", "correct"]
    )
    pairs = df.pivot(
        index=["world", "language", "arm"], columns="visible", values="correct"
    )
    assert pairs.shape[1] == 2 and not pairs.isna().any().any()
    return pairs.all(axis=1).unstack(["language", "arm"])


def main(path, out):
    pairs = audit(path)
    summary = recount(path)
    raw = pd.read_csv(path / "screen.csv")
    for r in summary.itertuples():
        assert pairs[r.language, r.arm].sum() == r.both
        for query in ("observer", "physical"):
            sub = raw[
                (raw.language == r.language)
                & (raw.condition == r.arm)
                & (raw["query"] == query)
            ]
            assert sub.correct.item() == getattr(r, query)
            assert sub.both.item() == (
                r.both if query == "observer" else r.physical_both
            )
    # Keep translations and prompt orders together when resampling histories.
    by_arm = np.stack(
        [pairs.loc[:, [(l, a) for l in LANGS]].mean(axis=1) for a in ARMS], axis=1
    )
    ids = np.random.default_rng(74).integers(len(pairs), size=(10000, len(pairs)))
    overall = []
    for i, arm in enumerate(ARMS):
        diff = 100 * (by_arm[:, i] - by_arm[:, 1])
        low, high = np.percentile(diff[ids].mean(axis=1), [2.5, 97.5])
        overall.append(
            [
                arm,
                summary.loc[summary.arm == arm, "both"].sum(),
                100 * by_arm[:, i].mean(),
                diff.mean(),
                low,
                high,
            ]
        )
    order = 100 * (by_arm[:, ARMS.index("reverse")] - by_arm[:, ARMS.index("fewshot")])
    print(
        "Seen-first minus missed-first, pp and paired interval",
        order.mean(),
        np.percentile(order[ids].mean(1), [2.5, 97.5]),
    )
    out.mkdir(exist_ok=False, parents=True)
    summary.to_csv(out / "by-language.csv", index=False, float_format="%.2f")
    totals = pd.DataFrame(
        overall, columns=["arm", "both", "mean_pct", "vs_local_pp", "low", "high"]
    )
    totals.to_csv(out / "overall.csv", index=False, float_format="%.2f")
    print(summary.pivot(index="language", columns="arm", values="both")[list(ARMS)])
    print(totals.round(2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
