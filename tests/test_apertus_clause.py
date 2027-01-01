from pathlib import Path


def test_apertus_clause(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    import pandas as pd

    from experiments.apertus_clause import choose, donors, passes, stats

    for lang in ["en", "fr"]:
        rows = list(donors(lang))
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a["gold"] != b["gold"] and a["idx"] == b["idx"]
            assert a["gold"].strip() in a["story"] and b["gold"].strip() in b["story"]
    base = pd.DataFrame(
        [
            {
                "language": "en",
                "world_id": "s",
                "visible": v,
                "query": q,
                "split": "select",
                "gold": "a",
                "pred": "a",
                "correct": True,
                "margin": 1,
                "idx": 1,
                "render_id": f"{q}-{v}",
                "arm": "swap",
                "gain": 1,
                "layer": 3,
            }
            for v in [True, False]
            for q in ["observer", "mover", "physical"]
        ]
    )
    edit = base.copy()
    edit.loc[edit["query"] == "observer", "margin"] = -1
    edit.loc[edit["query"] == "observer", "pred"] = "b"
    record = stats(base, edit, {1: False})
    assert record["wins"] == 2 and record["donor_valid"] == 0 and passes(record)
    edit.loc[0, "margin"] = 0
    assert not passes(stats(base, edit, {1: True}))
    assert choose([dict(record, layer=11), record]) == 3
