"""Recount all placements from option scores, retaining paired histories."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from placement import BASE, panels
from prompt_screen import LANGS, development, digest, panel


def read_run(path, prompts, worlds):
    manifest = json.loads((path / "manifest.json").read_text())
    assert digest(prompts) == manifest["rows"]
    expected = {p["render_id"]: p for p in prompts}
    assert (
        len(prompts)
        == len(expected)
        == json.loads((path / "status.json").read_text())["prompts"]
    )
    for shard in sorted((path / "screen").glob("*.json")):
        for r in json.loads(shard.read_text()):
            p = expected.pop(r["render_id"])
            for k in (
                "world_id",
                "template",
                "language",
                "query",
                "visible",
                "prompt_checksum",
                "examples",
                "codes",
                "gold",
            ):
                assert p[k] == r[k]
            w = worlds[r["world_id"]]
            q = r["query"]
            a, b = [w["variants"][v]["answers"][q] for v in ("0", "1")]
            assert (a != b) == (q == "observer")
            pos = w["choice_order"].index(b if r["visible"] else a)
            assert w["codes"][pos] == r["gold"]
            pred = int(np.argmax(r["logits"]))
            assert r["pred"] == w["codes"][pred]
            if path == BASE and r["template"] not in ("local", "fewshot", "reverse"):
                continue
            yield {
                "world": w["world_id"],
                "lang": r["language"],
                "arm": r["template"],
                "query": q,
                "seen": r["visible"],
                "correct": int(pred == pos),
                "valid": int(r["top"] in r["code_ids"]),
                "top": int(r["top"] == r["code_ids"][pos]),
            }
    assert not expected


def main(run, out):
    worlds = {w["world_id"]: w for w in development(74)}
    data = pd.DataFrame(
        [
            *read_run(BASE, list(panel(True)), worlds),
            *read_run(run, list(panels()), worlds),
        ]
    )
    table = data.pivot(
        index=["world", "lang", "arm"], columns=["query", "seen"], values="correct"
    )
    assert table.shape == (55 * 6 * 10, 4) and not table.isna().any().any()
    table.columns = ["_".join((q, "seen" if v else "missed")) for q, v in table.columns]
    table["both"] = table.observer_seen * table.observer_missed
    table["observer"] = table.observer_seen + table.observer_missed
    table["physical"] = table.physical_seen + table.physical_missed
    keys = ["lang", "arm"]
    summary = (
        table.groupby(keys)
        .sum()
        .join(data[data["query"] == "observer"].groupby(keys)[["top", "valid"]].sum())
    )
    summary["gate"] = (
        (summary.both >= 42) & (summary.observer >= 88) & (summary.physical >= 88)
    )
    for path in (run, BASE):
        for r in pd.read_csv(path / "screen.csv").itertuples():
            if r.condition not in data.arm.unique():
                continue
            row = summary.loc[(r.language, r.condition)]
            assert row[r.query] == r.correct
            if r.query == "observer":
                assert row.both == r.both and row.top == r.top_correct
    scores = table.both.unstack("arm")
    assert set(scores.index.get_level_values("lang")) == set(LANGS)
    ids = np.random.default_rng(74).integers(len(worlds), size=(10000, len(worlds)))
    rows = []
    for arm in scores:
        for ref in dict.fromkeys(
            [
                "local",
                "repeat_control",
                "fewshot" if arm.endswith("fewshot") else "reverse",
            ]
        ):
            if ref == arm:
                continue
            diff = scores[arm] - scores[ref]
            d = diff.groupby(level="world").mean().values * 100
            low, high = np.percentile(d[ids].mean(1), [2.5, 97.5])
            rows.append(
                [arm, ref, (diff == 1).sum(), (diff == -1).sum(), d.mean(), low, high]
            )
    out.mkdir(parents=True, exist_ok=False)
    summary.to_csv(out / "by-language.csv")
    pd.DataFrame(
        rows, columns=["arm", "reference", "gain", "loss", "delta_pp", "low", "high"]
    ).to_csv(out / "paired.csv", index=False, float_format="%.2f")
    print(summary.both.unstack().T)
    print(
        summary.groupby("arm").sum()[
            ["both", "observer", "physical", "top", "valid", "gate"]
        ]
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
