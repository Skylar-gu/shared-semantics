"""Synthetic regressions for the independent 48/48 analysis."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import qwen_holdout_split

    return qwen_holdout_split


def donors():
    return {l: np.ones(96, dtype=bool) for l in ("en", "fr", "zh")}


def predicts(letter):
    return [float(letter == c) for c in "STU"]


def panel(study):
    rows = []
    for i, visible, q in product(range(96), (False, True), study.QUESTIONS):
        gold = "S" if q == "observer" and not visible else "T"
        cf = "S" if q == "observer" and visible else "T"
        rows.append(
            {
                "world_id": f"pictured-dev-93-recipient-{i:03d}",
                "donor": f"pictured-dev-93-donor-{i:03d}",
                "query": q,
                "visible": visible,
                "codes": list("STU"),
                "gold": gold,
                "cf_gold": cf,
                "prompt_checksum": str(i),
                "clean_logits": predicts(gold),
                "clean_margin": 1.0,
                "clean": gold,
                "recipient_pair_ok": True,
                "donor_ok": True,
                "donor_copy": False,
            }
        )
    base = pd.DataFrame(rows)
    parts = []
    for s, t in product(study.LANGS, repeat=2):
        for arm in study.ARMS if s == t else study.ARMS[:4]:
            g = base.assign(source=s, target=t, arm=arm)
            g["pred"] = g.cf_gold if arm in ("opposite", "fixed") else g.gold
            g["logits"] = g.pred.map(predicts)
            parts.append(g)
    return pd.concat(parts, ignore_index=True)


def test_recount_locked_to_lexical_banks_with_stable_arms(study, tmp_path):
    table = panel(study)
    # Contrive a failure specific to the first lexical half. All foreign arms work.
    first = table.world_id.str[-3:].astype(int) < 48
    bad = (
        (table.source == "fr")
        & (table.target == "fr")
        & (table.arm == "opposite")
        & first
    )
    table.loc[bad, "pred"] = table.loc[bad, "clean"]
    table.loc[bad, "logits"] = table.loc[bad, "clean_logits"]
    # Reverse all foreign outcomes on the qualification half. They cannot select anything.
    crossed = first & (table.source != table.target)
    table.loc[crossed, "pred"] = table.loc[crossed, "clean"]
    table.loc[crossed, "logits"] = table.loc[crossed, "clean_logits"]
    path = tmp_path / "interventions.parquet"
    table.sample(frac=1.0, random_state=8).to_parquet(path, index=False)
    results = study.analyze(pd.read_parquet(path), donors())
    local = results["local"].set_index(["source", "split"])
    assert len(local) == 6 and local.screen.sum() == 5
    assert not local.loc[("fr", "qualification"), "screen"]
    assert local.loc[("fr", "validation"), "screen"]
    cross = results["transfer"]
    assert len(cross) == 6 and cross.screen.all() and cross.qualified.sum() == 2
    assert (
        cross.loc[(cross.source == "fr") | (cross.target == "fr"), "failed_locals"]
        .eq("fr-qualification")
        .all()
    )
    assert cross.wins.eq(96).all() and cross["pairs"].eq(48).all()
    assert cross.valid_draws.eq(5000).all() and cross.gap_upper.eq(0.0).all()
    arms = results["arms"]
    assert len(arms) == 72
    assert arms.loc[arms.target != arms.source, "split"].eq("validation").all()
    missed = results["failures"].set_index("criterion")
    assert (
        missed.loc["wins", "shortfall"] == 68 and missed.loc["lead", "shortfall"] == 29
    )


def test_masks_and_strict_third_choice_tie(study):
    table = panel(study)
    valid = donors()
    for lang, i in (("en", 48), ("zh", 51)):
        valid[lang][i] = False
        table.loc[
            (table.source == lang) & table.world_id.str.endswith(f"{i:03d}"), "donor_ok"
        ] = False
    specific = (
        (table.source == "zh")
        & (table.target == "en")
        & (table.arm == "opposite")
        & (~table.visible)
    )
    # The answer beats the clean option but ties a third option.
    idx = table.index[
        specific & table.world_id.str.endswith("052") & (table["query"] == "observer")
    ][0]
    table.at[idx, "logits"] = [0.0, 1.0, 1.0]
    # One physical answer changes despite a successful observer edit.
    idx = table.index[
        specific & table.world_id.str.endswith("053") & (table["query"] == "physical")
    ][0]
    table.at[idx, "logits"] = [1.0, 0.0, 0.0]
    table.at[idx, "pred"] = "S"
    results = study.analyze(table, valid)
    r = results["transfer"].set_index(["source", "target"]).loc["zh", "en"]
    assert r.n == 96 and r.eligible == 92 and r.clusters == 46 and r.local == 92
    assert r.all_wins == 95 and r.wins == 91 and r.ties == 1
    assert r.joint == 90 and r.all_joint == 94 and r.physical_lost == 1
    banks = results["banks"].set_index(["source", "target", "first_index"])
    assert len(banks) == 12
    first = banks.loc["zh", "en", 48]
    second = banks.loc["zh", "en", 72]
    assert (first.eligible, first.wins, first.joint) == (44, 43, 42)
    assert (second.eligible, second.wins, second.joint) == (48, 48, 48)
    assert r.remove == 46 and r["add"] == 45 and r.gap == pytest.approx(1 / 92)


def test_counts_use_exact_cutoffs(study):
    row = {
        "source": "fr",
        "target": "en",
        "observer_clean": 77,
        "physical_clean": 77,
        "clean_pairs": 36,
        "eligible": 96,
        "wins": 68,
        "add": 30,
        "remove": 38,
        "physical_stable": 87,
        "mover_stable": 87,
        "unrelated_stable": 87,
        "same_stable": 87,
        "donor_copy": 4,
        "lead": 29,
        "sham_lower": 0.001,
        "gap_upper": 0.10,
    }
    assert not study.failures(row)
    for k in (
        "observer_clean",
        "physical_clean",
        "clean_pairs",
        "wins",
        "lead",
        "mover_stable",
        "same_stable",
        "unrelated_stable",
        "physical_stable",
    ):
        assert study.failures({**row, k: row[k] - 1})[k][-1] == 1
    assert set(
        study.failures({**row, "donor_copy": 5, "sham_lower": 0.0, "gap_upper": 0.101})
    ) == {"donor_copy", "sham_lower", "gap_upper"}
    with pytest.raises(ValueError, match="Foreign score"):
        study.evaluate({}, {}, "qualification", "fr", "en")


def test_donor_ties_missing_rows_and_split_leakage(study):
    rows = [
        {
            "world_id": f"pictured-dev-93-donor-{i:03d}",
            "visible": v,
            "query": "observer",
            "logits": [1.0, 0.0, 0.0],
            "codes": list("STU"),
            "gold": "S",
            "margin": 1.0,
        }
        for i, v in product(range(96), (True, False))
    ]
    rows[96].update(logits=[1.0, 1.0, 0.0], margin=0.0)
    mask = study.donor_mask(rows[::-1])
    assert mask.sum() == 95 and not mask[48]
    with pytest.raises(ValueError):
        study.donor_mask(rows[:-1])
    g = panel(study).iloc[:768].copy()
    g.loc[0, "donor"] = "pictured-dev-93-donor-048"
    with pytest.raises(ValueError, match="Unmatched donor"):
        study.read_arm(g, mask, [])


def test_validation_failure_cannot_be_rescued_by_first_bank_or_pooling(study):
    table = panel(study)
    # 86/96 stable on the second half misses a 90% requirement by one.
    subset = (
        (table.source == "zh")
        & (table.target == "zh")
        & (table.arm == "opposite")
        & (table["query"] == "unrelated")
    )
    ids = table.index[subset & (table.world_id.str[-3:].astype(int) >= 48)][:10]
    for i in ids:
        table.at[i, "pred"] = "S"
        table.at[i, "logits"] = [1.0, 0.0, 0.0]
    results = study.analyze(table, donors())
    zh = results["local"].query("source=='zh'").set_index("split")
    assert zh.loc["qualification", "screen"]
    assert not zh.loc["validation", "screen"]
    assert zh.unrelated_stable.sum() == 182
    assert zh.loc["validation", "failed"] == "unrelated_stable"
    foreign = results["transfer"]
    assert foreign.qualified.sum() == 2
    assert (foreign.failed_locals == "zh-validation").sum() == 4
    assert (results["failures"].shortfall == 1).all()


def test_control_destination_requires_a_matched_move(study):
    from qwen_holdout_controls import destination_shared

    def world(item, destination):
        return {
            "initial": [2, 0],
            "variants": {
                str(i): {
                    "events": [
                        {"object": item, "destination": destination, "visible": bool(i)}
                    ]
                }
                for i in (0, 1)
            },
        }

    assert destination_shared(world(0, 0))
    assert destination_shared(world(1, 2))
    assert not destination_shared(world(1, 1))
    with pytest.raises(ValueError):
        destination_shared(world(0, 2))
    bad = world(0, 0)
    bad["variants"]["1"]["events"][0]["destination"] = 1
    with pytest.raises(ValueError):
        destination_shared(bad)
