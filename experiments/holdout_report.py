"""Recount strict outcomes and whole-history intervals from system-free logits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ("en", "fr", "zh")
QUESTIONS = ("observer", "unrelated", "physical", "mover")
DRAWS = np.random.default_rng(93).multinomial(96, [1 / 96] * 96, 5000)


def margin(logits, codes, letter):
    j = list(codes).index(letter)
    return logits[j] - max(s for i, s in enumerate(logits) if i != j)


def group(frame):
    if len(frame) != 768 or frame.render_id.duplicated().any():
        raise ValueError("Incomplete panel")
    g = frame.sort_values(["world_id", "visible"])
    q = {name: g[g["query"] == name].reset_index(drop=True) for name in QUESTIONS}
    obs = q["observer"]
    keys = ["world_id", "visible", "donor"]
    if (
        len(obs) != 192
        or obs.world_id.nunique() != 96
        or obs.donor.nunique() != 96
        or obs.visible.tolist() != [False, True] * 96
    ):
        raise ValueError("Malformed changed pairs")
    keep = np.ones(len(obs), bool)
    stats = {}
    for name, p in q.items():
        if (
            not obs[keys].equals(p[keys])
            or not (p.gold.ne(p.cf_gold) == (name == "observer")).all()
        ):
            raise ValueError("Unmatched questions")
        before = np.array(
            [margin(r.clean_logits, r.codes, r.gold) for r in p.itertuples()]
        )
        np.testing.assert_allclose(before, p.clean_margin)
        same = p.pred.eq(p.clean).to_numpy()
        if name != "observer":
            keep &= same
        stats[name + "_stable"] = int(same.sum())
        stats[name + "_clean"] = int((before > 0).sum())
        stats[name + "_correct"] = int((p.margin > 0).sum())
    edited = np.array([margin(r.logits, r.codes, r.cf_gold) for r in obs.itertuples()])
    stats.update(
        clean_pairs=int((obs.clean_margin.to_numpy() > 0).reshape(96, 2).all(1).sum()),
        all_wins=int((edited > 0).sum()),
        all_ties=int((edited == 0).sum()),
        all_joint=int(((edited > 0) & keep).sum()),
        donor_copy=int(obs.donor_copy.sum()),
        norm=obs.patch_norm.mean(),
        outside=obs.outside.mean(),
    )
    info = obs[
        [
            *keys,
            "clean",
            "gold",
            "cf_gold",
            "clean_margin",
            "recipient_pair_ok",
            "prompt_checksum",
            "donor_ok",
            "pred",
            "margin_shift",
        ]
    ].copy()
    info["win"] = edited > 0
    info["joint"] = (edited > 0) & keep
    info["tie"] = edited == 0
    return stats, info


def stats_for(source, target, groups):
    local = groups[target, target, "opposite"][1]
    foreign = groups[source, target, "opposite"][1]
    fields = [
        "world_id",
        "visible",
        "donor",
        "clean",
        "gold",
        "cf_gold",
        "clean_margin",
        "prompt_checksum",
        "recipient_pair_ok",
    ]
    valid = ((local.clean_margin > 0) & local.donor_ok & foreign.donor_ok).to_numpy()
    den = valid.sum()
    paired = valid & local.recipient_pair_ok.to_numpy()
    n = DRAWS @ valid.reshape(96, 2).sum(1)

    def rate(win):
        return (DRAWS @ (valid & win).reshape(96, 2).sum(1))[n > 0] / n[n > 0]

    def quantile(x, q):
        return np.quantile(x, q) if len(x) else np.nan

    output = []
    data = {}
    for arm in ("opposite", "same", "reverse", "random", "fixed", "identity"):
        owner = source if arm not in ("fixed", "identity") else target
        raw, obs = groups[owner, target, arm]
        if not local[fields].equals(obs[fields]) or not groups[
            owner, target, "opposite"
        ][1].donor_ok.equals(obs.donor_ok):
            raise ValueError("Changed recipient, donor, or prompt")
        hits = valid & obs.win.to_numpy()
        result = dict(
            source=source,
            target=target,
            arm=arm,
            n=192,
            eligible=den,
            clusters=int(valid.reshape(96, 2).any(1).sum()),
            pair_eligible=paired.sum(),
            pair_wins=(paired & obs.win.to_numpy()).sum(),
            wins=hits.sum(),
            joint=(valid & obs.joint.to_numpy()).sum(),
            ties=(valid & obs.tie.to_numpy()).sum(),
            local=(valid & local.win.to_numpy()).sum(),
            add=hits[::2].sum(),
            add_n=valid[::2].sum(),
            remove=hits[1::2].sum(),
            remove_n=valid[1::2].sum(),
            mean_shift=obs.loc[valid, "margin_shift"].mean(),
            **raw,
        )
        data[arm] = result, rate(obs.win.to_numpy())
        output.append(result)
    row, rates = data["opposite"]
    sham = rates - np.maximum(data["random"][1], data["reverse"][1])
    gaps = rate(local.win.to_numpy()) - rates
    row.update(
        lower=quantile(rates, 0.025),
        upper=quantile(rates, 0.975),
        gap=(row["local"] - row["wins"]) / den if den else np.nan,
        gap_upper=quantile(gaps, 0.95),
        sham_lower=quantile(sham, 0.025),
        fixed_agree=int(foreign.pred.eq(groups[target, target, "fixed"][1].pred).sum()),
    )
    row["screen"] = bool(
        den > 0
        and row["clean_pairs"] >= 72
        and min(row["observer_clean"], row["physical_clean"]) >= 154
        and row["wins"] >= 0.7 * den
        and min(row["add"], row["remove"]) > 0
        and min(
            [row[q + "_stable"] for q in QUESTIONS[1:]]
            + [data["same"][0]["observer_stable"]]
        )
        >= 173
        and row["donor_copy"] < 0.05 * 192
        and row["sham_lower"] > 0
        and row["wins"] - max(data[a][0]["wins"] for a in ("random", "reverse"))
        >= 0.3 * den
        and row["gap_upper"] <= 0.10
    )
    return output


def report(out):
    table = pd.read_parquet(out / "interventions.parquet")
    groups = {
        key: group(frame) for key, frame in table.groupby(["source", "target", "arm"])
    }
    rows = [
        row for tgt in LANGS for src in LANGS for row in stats_for(src, tgt, groups)
    ]
    if len(groups) != 42:
        raise ValueError("Unexpected arm count")
    passed = {
        r["source"] for r in rows if r["source"] == r["target"] and r.get("screen")
    }
    for r in rows:
        if r["arm"] == "opposite":
            r["locals_pass"] = {r["source"], r["target"]} <= passed
            r["qualified"] = r["screen"] and r["locals_pass"]
    result = pd.DataFrame(rows)
    result.to_csv(out / "summary.csv", index=False)
    print(
        result.loc[
            result.arm == "opposite",
            [
                "source",
                "target",
                "clean_pairs",
                "eligible",
                "wins",
                "joint",
                "gap_upper",
                "screen",
                "qualified",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    report(parser.parse_args().out)
