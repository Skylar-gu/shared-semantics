from pathlib import Path

import pandas as pd


def test_clustered_pairing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    from experiments.part2_report import effect

    values = pd.DataFrame(
        {"wins": [1, 0, 1, 1], "eligible": [1, 0, 1, 1]}, index=["a", "a", "b", "b"]
    )
    assert effect(values) == {"clusters": 2, "estimate": 1, "lo": 1, "hi": 1}
    values.loc[:, ["wins", "eligible"]] = 0
    assert effect(values)["estimate"] is None


def test_no_strict_preference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    from experiments.apertus_gain import select, summarize

    rows = []
    for arm, gain, delta in [("clean", 0, 1), ("random", 1, 1), ("swap", 1, 0)]:
        for i in [0, 16]:
            for v in [True, False]:
                for q in ["observer", "mover", "physical"]:
                    rows.append(
                        {
                            "world_id": f"test-{i:03d}",
                            "language": "en",
                            "visible": v,
                            "query": q,
                            "arm": arm,
                            "gain": gain,
                            "pred": "a",
                            "gold": "a",
                            "correct": True,
                            "margin": delta if q == "observer" else 1,
                            "norm": 0,
                            "outside": 0,
                        }
                    )
    result = summarize(pd.DataFrame(rows))
    row = result[(result.arm == "swap") & (result.split == "select")].iloc[0]
    assert row.eligible == row.ties == 2
    assert row.wins == 0 and select(result) == {"en": None}
