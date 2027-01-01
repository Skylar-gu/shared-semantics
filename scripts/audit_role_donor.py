"""Recompute the two-witness assignment experiment from literal English stories and logits."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ARMS = ("clean", "swap", "same", "random", "self_full")
QUESTIONS = ("A", "B", "physical", "mover")


def parse(r):
    start, move, first, last = r["story"].removesuffix(".").split(". ")
    names, rest = start.split(" all know that ")
    cast = names.replace(",", "").replace(" and ", " ").split()
    mover = move.split()[0]
    witnesses = [who for who in cast if who != mover]
    clauses = [c.split(" ", 1) for c in (first, last)]
    assert {name for name, _ in clauses} == set(witnesses) and len(witnesses) == 2
    assert {s for _, s in clauses} == {"sees this move", "does not see this move"}
    observed = {name: s.startswith("sees") for name, s in clauses}
    start_color = " " + rest.split()[-2]
    end_color = " " + move.split()[-2]
    assert set(r["codes"]) == {start_color, end_color}
    assert r["positive_first"] == observed[clauses[0][0]]
    assert r["aligned"] == (clauses[0][0] == witnesses[0])
    q = r["query"]
    if q in ("A", "B"):
        who = re.match(r" In (\w+)’s view,", r["text"].removeprefix(r["story"]))[1]
        assert observed[who] == (r["access"]["AB".index(q)] == "1")
        assert r["gold"] == (end_color if observed[who] else start_color)
    else:
        assert r["gold"] == end_color
    return (observed[clauses[0][0]], observed[witnesses[0]])


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def audit(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    panels = json.loads((folder / "panels.json").read_text())
    assert (
        meta["panels"] == digest(panels)
        and status["complete"]
        and status["manifest"] == digest(meta)
    )
    assert meta["block"] == 7
    facts = {}
    for group in panels.values():
        for r in group:
            assert (
                r["prompt_checksum"] == hashlib.sha256(r["text"].encode()).hexdigest()
            )
            value = parse(r)
            assert facts.setdefault(r["story_id"], value) == value
    for r in panels["dev"]:
        pos, seen = facts[r["story_id"]]
        assert facts[r["swap"]] == (pos, not seen)
        assert facts[r["same"]] == (pos, seen)
    coords = torch.load(
        folder / "coordinates.pt", map_location="cpu", weights_only=True
    )
    np.testing.assert_allclose(
        (coords["axis"] * coords["orth"]).sum(-1), 0.0, atol=1e-5
    )
    z = {
        r["story_id"]: x.numpy()
        for r, x in zip(panels["donor"][::4], coords["donors"], strict=True)
    }

    def read(arm):
        frame = pd.read_parquet(folder / (arm + ".parquet"))
        groups = {}
        for r, x in zip(
            panels["donor" if arm == "donor" else "dev"],
            frame.itertuples(),
            strict=True,
        ):
            for k in ("render_id", "gold", "prompt_checksum", "story_id", "query"):
                assert r[k] == getattr(x, k)
            if arm in ("swap", "random", "same"):
                np.testing.assert_array_equal(
                    x.requested, z[r["same" if arm == "same" else "swap"]]
                )
            j = r["codes"].index(x.gold)
            assert (
                x.logits[j] - x.logits[1 - j] == x.margin
                and x.pred == r["codes"][np.argmax(x.logits)]
            )
            groups.setdefault(x.story_id, {})[x.query] = x
        assert len(groups) == 384 and all(
            set(g) == set(QUESTIONS) for g in groups.values()
        )
        return groups

    donor = read("donor")
    arms = {arm: read(arm) for arm in ARMS}
    for name in ("swap", "same", "random", "self_full"):
        requests = arms[name]
        assert all(
            len({tuple(x.requested) for x in group.values()}) == 1
            for group in requests.values()
        )
        before, want, after = [
            np.stack([getattr(x, field) for g in requests.values() for x in g.values()])
            for field in ("before", "requested", "after")
        ]
        target = before if name == "random" else want
        relative_error = np.linalg.norm(after - target) / np.linalg.norm(want - before)
        print(name, "relative projection error", float(relative_error))
        assert relative_error < 0.05
    reported = pd.read_csv(folder / "summary.csv").set_index("arm")
    scores = []
    groups = {}
    for sid, original in arms["clean"].items():
        a = original["A"]
        donor_valid = all(
            donor[d][q].margin > 0 for d in (a.swap, a.same) for q in "AB"
        )
        ok = {q: donor_valid and original[q].margin > 0 for q in "AB"}
        eligible = ok["A"] and ok["B"]
        for arm, panel in arms.items():
            trial = panel[sid]
            changed = {q: trial[q].margin < 0 for q in "AB"}
            both = changed["A"] and changed["B"]
            stable = {q: trial[q].pred == original[q].pred for q in QUESTIONS}
            protected = stable["mover"] and stable["physical"]
            n = groups.setdefault(arm, Counter())
            n.update(
                {
                    "eligible": eligible,
                    "both": eligible and both,
                    "joint": eligible and both and protected,
                    "all_both": both,
                    "all_joint": both and protected,
                }
            )
            for q in QUESTIONS:
                n[q + "_stable"] += stable[q]
                n[q + "_correct"] += trial[q].margin > 0
                if q in ok:
                    n[q + "_eligible"] += ok[q]
                    n[q + "_win"] += ok[q] and changed[q]
                    n[q + "_joint"] += ok[q] and changed[q] and protected
                    n[q + "_ties"] += ok[q] and trial[q].margin == 0
                    n[q + "_all"] += changed[q]
            scores.append(
                {
                    "arm": arm,
                    "world_id": a.world_id,
                    "positive_first": a.positive_first,
                    "eligible": eligible,
                    "both": eligible and both,
                    "joint": eligible and both and protected,
                    "any_one": eligible and (changed["A"] != changed["B"]),
                    "all_both": both,
                }
            )
    for arm, values in groups.items():
        for k, v in values.items():
            assert reported.loc[arm, k] == v, (arm, k, v)
    scores = pd.DataFrame(scores)
    agg = scores.groupby(["arm", "positive_first"]).sum(numeric_only=True)
    worlds = scores.groupby(["arm", "world_id"]).sum(numeric_only=True)
    den = worlds.loc["swap"].eligible.to_numpy()
    effect = (worlds.loc["swap"].joint - worlds.loc["random"].joint).to_numpy()
    draws = np.random.default_rng(31).multinomial(96, [1 / 96] * 96, 5000)
    n = draws @ den
    if n.sum():
        interval = np.quantile((draws @ effect)[n > 0] / n[n > 0], [0.025, 0.975])
        np.testing.assert_allclose(interval, status["joint_over_random"])
    return reported, agg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary, order = audit(args.folder)
    args.out.mkdir(exist_ok=False, parents=True)
    summary.to_csv(args.out / "summary.csv")
    order.to_csv(args.out / "by-order.csv")
    (args.out / "status.json").write_bytes((args.folder / "status.json").read_bytes())
    print(
        summary[
            [
                "eligible",
                "both",
                "joint",
                "all_both",
                "all_joint",
                "A_win",
                "B_win",
                "physical_stable",
                "mover_stable",
            ]
        ].to_string()
    )
