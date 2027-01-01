"""Recount the original local gates on the default listing only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from qwen_holdout_split import failures


def screen(folder):
    def load(f):
        return json.loads((folder / f"{f}.json").read_text())

    panels = load("panels")
    worlds, links, prompts = panels["recipient"]
    donors, _, donor_prompts = panels["donor"]
    assert [links[w["world_id"]] for w in worlds] == [w["world_id"] for w in donors]

    def parse(name, rows=prompts):
        d = load(name)
        logits = np.asarray([r["logits"] for r in d])
        assert logits.shape == (len(rows), 3) and np.isfinite(logits).all()
        shape = (96, 2, -1)
        pred = logits.argmax(-1).reshape(shape)
        strict = ((logits == logits.max(-1, keepdims=True)).sum(-1) == 1).reshape(shape)
        gold = np.array([p["codes"].index(p["gold"]) for p in rows]).reshape(shape)
        assert all(
            p["codes"] == rows[i ^ (len(rows) // 192)]["codes"]
            for i, p in enumerate(rows)
        )
        return pred, strict & (pred == gold), strict & (pred == gold[:, ::-1])

    clean, valid, _ = parse("0-clean")
    target = valid[:, :, 0]
    eligible = target & parse("donor", donor_prompts)[1].all((1, 2))[:, None]
    local, _, counter = parse("0-local")
    stable = local == clean
    same = parse("0-same")[0] == clean
    top = np.array([r["top"] for r in load("0-local")[::4]]).reshape(96, 2)
    donor_gold = np.array(
        [p["code_ids"][p["codes"].index(p["gold"])] for p in donor_prompts]
    ).reshape(96, 2)[:, ::-1]
    wins = counter[:, :, 0] & eligible
    shams = [parse("0-" + k)[2][:, :, 0] & eligible for k in ("reverse", "random")]
    for j in (0, 48):
        ix = slice(j, j + 48)
        e = eligible[ix]
        d = np.random.default_rng(93).multinomial(48, [1 / 48] * 48, 5000)
        denom = d @ e.sum(1)
        gaps = d @ wins[ix].sum(1) - np.maximum.reduce(
            [d @ arm[ix].sum(1) for arm in shams]
        )
        valid_boot = denom > 0
        row = {
            "source": folder.name,
            "target": folder.name,
            "split": 1 + j // 48,
            "pairs": 48,
            "clean_pairs": target[ix].all(1).sum(),
            "observer_clean": target[ix].sum(),
            "physical_clean": valid[ix, :, 2].sum(),
            "eligible": e.sum(),
            "wins": wins[ix].sum(),
            "joint": (wins[ix] & stable[ix, :, 1:].all(-1)).sum(),
            "add_n": e[:, 0].sum(),
            "remove_n": e[:, 1].sum(),
            "add": wins[ix, 0].sum(),
            "remove": wins[ix, 1].sum(),
            "same_stable": same[ix, :, 0].sum(),
            "donor_copy": (top[ix] == donor_gold[ix]).sum(),
            "reverse": shams[0][ix].sum(),
            "random": shams[1][ix].sum(),
            "lead": wins[ix].sum() - max(arm[ix].sum() for arm in shams),
            "sham_lower": np.quantile(gaps[valid_boot] / denom[valid_boot], 0.025)
            if valid_boot.any()
            else np.nan,
        }
        for k, q in enumerate(("observer", "unrelated", "physical", "mover")):
            row[q + "_stable"] = stable[ix, :, k].sum()
        row["failed"] = " ".join(failures(row))
        yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pd.DataFrame([r for f in args.folders for r in screen(f)]).to_csv(
        args.out, index=False
    )
