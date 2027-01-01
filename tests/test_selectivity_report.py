import json

import pytest

from shared_computation.selectivity_report import ARMS, CONTROLS, summarize


def panel(folder):
    for arm in ARMS:
        rows = []
        questions = (
            ("observer", *CONTROLS) if arm == "trained" else ("observer", "unrelated")
        )
        for w in range(4):
            for v in (False, True):
                for q in questions:
                    target = q == "observer"
                    gold = int(target and v)
                    cf = int(target and not v)
                    clean = 1 if q == "unrelated" and w == 0 else gold
                    pred = clean
                    if arm == "trained":
                        if target and w < 2:
                            pred = cf
                        elif q == "unrelated" and w in (0, 1):
                            pred = 1 - clean
                    rows.append(
                        {
                            "world_id": w,
                            "donor": w ^ 1,
                            "query": q,
                            "visible": v,
                            "gold": gold,
                            "cf_gold": cf,
                            "clean": clean,
                            "pred": pred,
                            "render_id": f"{w}/{v}/{q}",
                            "donor_ok": True,
                            "patch_norm": 1,
                            "margin_shift": 0,
                        }
                    )
        (folder / f"{arm}_0.json").write_text(
            json.dumps(rows[::-1] if arm == "full" else rows)
        )


def test_selectivity(tmp_path):
    panel(tmp_path)
    result = summarize(tmp_path, draws=500)
    paired = result["trained_minus_full"]
    assert paired["observer"]["eligible"]["ci95"] == [0, 1]
    assert paired["observer"]["eligible"]["rate"] == 0.5
    assert paired["observer"]["seen_to_unseen"]["n"] == 4
    assert paired["stability"]["unrelated"]["rate"] == -0.5
    assert paired["unrelated_accuracy"]["rate"] == 0
    controls = result["arms"]["trained"]["controls"]
    assert controls["unrelated"]["correct_to_wrong"]["rate"] == 2 / 6
    assert controls["unrelated"]["wrong_to_correct"]["rate"] == 1
    assert controls["physical"]["wrong_to_correct"]["rate"] is None
    assert controls["pooled"]["stability"]["n"] == 24
    assert result["donor_pairs"] == 2


def test_bad_matches(tmp_path):
    panel(tmp_path)
    path = tmp_path / "random_0.json"
    records = json.loads(path.read_text())
    path.write_text(json.dumps(records + records))
    with pytest.raises(ValueError, match="duplicate"):
        summarize(tmp_path)
    records[0]["donor"] = 2
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="Unmatched"):
        summarize(tmp_path)
    for arm in ARMS:
        path = tmp_path / f"{arm}_0.json"
        records = json.loads(path.read_text())
        for row in records:
            row["donor_ok"] = False
        path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="eligibility"):
        summarize(tmp_path)
