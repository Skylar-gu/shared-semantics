from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
import pytest

from experiments import apertus_codes as c


def test_randomization_balanced_and_disjoint():
    plan = c.assignments()
    assert plan == c.assignments()
    expected = Counter(product(c.BOOKS, [0, 1], [0, 1]))
    for i in range(4):
        assert Counter(plan[i::4]) == expected
    names = " ".join(c.CASTS.values()).split()
    assert len(set(names)) == 8
    assert not set(names) & set(" ".join(c.t.CASTS.values()).split())


@pytest.mark.parametrize("condition", c.CASTS)
def test_translations_code_assignments_and_labels(condition):
    en, fr = [list(c.panel(l, condition)) for l in c.t.LANGS]
    assert len({r["render_id"] for r in en + fr}) == 1536
    for x, y in zip(en, fr, strict=True):
        assert all(
            x[k] == y[k]
            for k in (
                "world_id",
                "idx",
                "codes",
                "visible",
                "query",
                "physical",
                "mover",
                "object",
                "gold",
            )
        )
    for lang, rows in zip(c.t.LANGS, (en, fr), strict=True):
        assert len({r["text"] for r in rows}) == 768
        assert len({r["story"] for r in rows}) == 192
        assert [r["idx"] for r in rows[::8]] == [
            r["idx"]
            for r in c.t.panel(lang, "check")
            if r["query"] == "observer" and not r["visible"]
        ]
        for i, r in enumerate(rows):
            assert not set(r["codes"]) & set(c.t.COLORS[lang][-1])
            assert (r["gold"] != rows[i ^ 4]["gold"]) == (r["query"] == "observer")
            assert r["text"].endswith("in box" if lang == "en" else "dans la boîte")
            assert r["text"].startswith(r["story"])
            assert r["text"][len(r["story"]) :].count(",") == 2 * (
                r["query"] == "mover"
            )
            red, white = r["codes"]
            if condition == "coded":
                head = r["story"].split(".")[0]
                assert (
                    "red box is box" if lang == "en" else "rouge est la boîte"
                ) + red in head
                assert (
                    "white box is box" if lang == "en" else "blanche est la boîte"
                ) + white in head
                assert (head.index(red) > head.index(white)) == bool(r["first"])
            else:
                start = r["codes"][1 - r["physical"]]
                end = r["codes"][r["physical"]]
                prefix = "box" if lang == "en" else "boîte"
                assert r["story"].index(prefix + start) < r["story"].index(prefix + end)


@pytest.mark.parametrize(("fail", "runs"), [("behavior", 2), ("local", 10), (None, 18)])
def test_bilingual_gates(monkeypatch, tmp_path, fail, runs):
    panels = {cond: {l: list(c.panel(l, cond)) for l in c.t.LANGS} for cond in c.CASTS}
    donors = {lang: lang for lang in c.t.LANGS}
    calls = []

    def mock(net, tok, rows, axis, source, arm):
        target = rows[0]["language"]
        calls.append((rows[0]["split"], source, target, arm))
        frame = pd.DataFrame(rows)
        frame["margin"] = 1.0
        if arm == "clean" and target == "fr" and fail == "behavior":
            frame.loc[frame["query"] == "observer", "margin"] = 0.0
        if arm == "swap" and not (target == "fr" and fail == "local"):
            frame.loc[frame["query"] == "observer", "margin"] = -1.0
        frame["pred"] = [
            r["gold"]
            if r["margin"] > 0
            else next(x for x in r["codes"] if x != r["gold"])
            for r in frame.to_dict("records")
        ]
        frame["top_correct"] = frame.margin.gt(0)
        frame["outside"] = frame["norm"] = 0.0
        return frame

    monkeypatch.setattr(c.t, "forward", mock)
    monkeypatch.setattr(c.t, "save_frame", lambda *args: None)
    c.run(None, None, panels, None, donors, np.ones(96, dtype=bool), tmp_path)
    df = pd.read_csv(tmp_path / "qualification.csv")
    assert len(calls) == len(df) == 2 * runs
    for cond in c.CASTS:
        work = [(s, t, arm) for condition, s, t, arm in calls if condition == cond]
        assert work[:2] == [("en", "en", "clean"), ("fr", "fr", "clean")]
        if fail:
            assert all(s == t for s, t, _ in work)
        else:
            assert all(s != t for s, t, _ in work[10:])
            assert all(s == t for s, t, _ in work[:10])
