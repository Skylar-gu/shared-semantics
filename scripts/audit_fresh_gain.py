"""Recount the independent Mandarin development panel from prompts and logits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from qwen_holdout_split import failures

GAIN = 1.4209741353988647


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read(run):
    def load(f):
        return json.loads((run / f"{f}.json").read_text())

    manifest, status = load("manifest"), load("status")
    panels = load("panels")
    assert (
        manifest["gain"] == GAIN
        and manifest["seed"] == 147
        and manifest["panels"] == digest(panels)
    )
    assert status["complete"] and status["manifest"] == digest(manifest)
    for k, h in status["hashes"].items():
        assert hashlib.sha256((run / f"{k}.json").read_bytes()).hexdigest() == h
    recipients, links, rows = panels["recipient"]
    donors, reverse, donor_rows = panels["donor"]
    assert len(links) == len(reverse) == len(recipients) == len(donors) == 96
    for w, d in zip(recipients, donors, strict=True):
        assert (
            links[w["world_id"]] == d["world_id"]
            and reverse[d["world_id"]] == w["world_id"]
        )
        for key in ("locations", "objects", "agents", "codes"):
            assert set(w[key]).isdisjoint(d[key])
    for worlds, batch, queries in (
        (recipients, rows, ["observer", "unrelated", "physical", "mover"]),
        (donors, donor_rows, ["observer"]),
    ):
        for j, r in enumerate(batch):
            i = j // (len(queries) * 2)
            v = (j // len(queries)) % 2
            q = queries[j % len(queries)]
            w = worlds[i]
            assert (
                r["world_id"] == w["world_id"]
                and r["visible"] == bool(v)
                and r["query"] == q
            )
            e = w["variants"][str(v)]["events"][0]
            m = e["object"]
            gold = (
                w["initial"][1 - m]
                if q == "unrelated"
                else (
                    w["initial"][m] if q == "observer" and not v else e["destination"]
                )
            )
            assert r["code_to_index"][r["gold"]] == gold

    def score(arm):
        data = load(arm)
        prompts = donor_rows if arm == "donor" else rows
        assert [r["render_id"] for r in data] == [p["render_id"] for p in prompts]
        logits = np.asarray([r["logits"] for r in data])
        assert logits.shape == (len(prompts), 3) and np.isfinite(logits).all()
        choices = np.asarray([p["codes"] for p in prompts])[
            np.arange(len(data)), logits.argmax(1)
        ]
        np.testing.assert_array_equal(choices, [r["pred"] for r in data])
        pred = choices.reshape(96, 2, -1)
        tie = ((logits == logits.max(1, keepdims=True)).sum(-1) > 1).reshape(pred.shape)
        labels = np.array([p["gold"] for p in prompts]).reshape(pred.shape)
        return pred, tie, (pred == labels) & ~tie, (pred == labels[:, ::-1]) & ~tie

    clean, _, valid, _ = score("clean")
    donor_ok = score("donor")[2][:, :, 0].all(1)
    donor_ids = np.array(
        [p["code_ids"][p["codes"].index(p["gold"])] for p in donor_rows]
    ).reshape(96, 2)[:, ::-1]
    coordinates = load("coordinates")
    recipient, donor = (np.array(coordinates[k]) for k in ("recipient", "donor"))
    table = {
        "eligible": valid[:, :, 0] & donor_ok[:, None],
        "paired": valid[:, :, 0].all(1).repeat(2).reshape(96, 2),
        "clean": valid[:, :, 0],
        "physical": valid[:, :, 2],
    }
    for arm in ("unit", "scaled", "same", "reverse", "random"):
        data = load(arm)
        pred, tie, _, correct = score(arm)
        expected = (donor if arm == "same" else donor[:, ::-1]) - recipient
        expected *= 1 if arm == "unit" else (-GAIN if arm == "reverse" else GAIN)
        lengths = np.array([r["norm"] for r in data]).reshape(96, 2, 4)
        delta = np.array([r["shift"] for r in data]).reshape(96, 2, 4, 4)
        np.testing.assert_array_equal(delta, delta[:, :, :1].repeat(4, axis=2))
        np.testing.assert_allclose(
            lengths,
            np.linalg.norm(expected, axis=-1)[:, :, None].repeat(4, axis=2),
            atol=0.0004,
            rtol=0.0001,
        )
        if arm != "random":
            np.testing.assert_allclose(
                delta[:, :, 0], expected, atol=0.0004, rtol=0.0001
            )
        table[arm] = correct[:, :, 0]
        table[arm + "_ties"] = tie[:, :, 0]
        table[arm + "_joint"] = correct[:, :, 0] & (
            pred[:, :, 1:] == clean[:, :, 1:]
        ).all(2)
        for k, q in enumerate(("observer", "unrelated", "physical", "mover")):
            table[arm + "_" + q] = pred[:, :, k] == clean[:, :, k]
        table[arm + "_copy"] = (
            np.array([r["top"] for r in data[::4]]).reshape(96, 2) == donor_ids
        )
    return table


def summarize(t):
    result = []
    for label, idx in [
        ("first", slice(0, 48)),
        ("second", slice(48, 96)),
        ("all", slice(96)),
    ]:
        s = {k: x[idx] for k, x in t.items()}
        mask = s["eligible"]
        n = len(mask)
        draws = np.random.default_rng(93).multinomial(n, [1 / n] * n, 5000)
        denom = draws @ mask.sum(1)
        valid = denom > 0

        def rates(k, m=mask, d=draws, v=valid, den=denom, g=s):
            return (d @ (g[k] & m).sum(1))[v] / den[v]

        gains = rates("scaled") - rates("unit")
        sham = rates("scaled") - np.maximum(rates("random"), rates("reverse"))
        hits = s["scaled"] & mask
        r = {
            "split": label,
            "source": "zh",
            "target": "zh",
            "pairs": n,
            "clean_pairs": s["paired"].sum() // 2,
            "observer_clean": s["clean"].sum(),
            "physical_clean": s["physical"].sum(),
            "eligible": mask.sum(),
            "add_n": mask[:, 0].sum(),
            "remove_n": mask[:, 1].sum(),
            "wins": hits.sum(),
            "add": hits[:, 0].sum(),
            "remove": hits[:, 1].sum(),
            "same_stable": s["same_observer"].sum(),
            "donor_copy": s["scaled_copy"].sum(),
            "sham_lower": np.quantile(sham, 0.025),
            "gain_low": np.quantile(gains, 0.025),
            "gain_high": np.quantile(gains, 0.975),
        }
        for key in ("unrelated", "physical", "mover"):
            r[key + "_stable"] = s["scaled_" + key].sum()
        for arm in ("unit", "scaled", "same", "reverse", "random"):
            success = mask & s[arm]
            r.update(
                {
                    arm + "_wins": success.sum(),
                    arm + "_add": success[:, 0].sum(),
                    arm + "_remove": success[:, 1].sum(),
                    arm + "_all": s[arm].sum(),
                    arm + "_joint": (mask & s[arm + "_joint"]).sum(),
                    arm + "_ties": s[arm + "_ties"].sum(),
                    arm + "_stationary_changes": (~s[arm + "_unrelated"]).sum(),
                }
            )
        r["lead"] = hits.sum() - max(r["reverse_wins"], r["random_wins"])
        r["failed"] = " ".join(failures(r)) if label != "all" else "descriptive only"
        result.append(r)
    return pd.DataFrame(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    t = read(args.run)
    result = summarize(t)
    args.out.mkdir(exist_ok=False, parents=True)
    result.to_csv(args.out / "summary.csv", index=False)
    pd.DataFrame(
        {
            "layout": np.arange(96).repeat(2),
            "seen": np.tile([False, True], 96),
            **{k: x.ravel() for k, x in t.items()},
        }
    ).to_csv(args.out / "trials.csv", index=False)
    print(result.T.to_string())
