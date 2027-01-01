"""Regression checks for the blind review packets and translation contrasts."""

import csv
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def repo(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.chdir(root)


def test_review_roundtrip_and_blinding(monkeypatch, tmp_path):
    from experiments import language_recount as audit
    from experiments.translation_check import sentences

    out = tmp_path / "forms"
    monkeypatch.setattr("sys.argv", ["recount", "--out", str(out)])
    audit.main()
    ids = set()
    for lang in ("sw", "ha", "yo"):
        for path in (audit.ORIGINAL / f"{lang}.csv", out / f"{lang}-supplement.csv"):
            for row in audit.read(path):
                assert row["id"] not in ids
                ids.add(row["id"])
                assert not any(
                    v for k, v in row.items() if k not in ("id", "story_and_question")
                )
    assert len(ids) == 80
    for path in out.glob("*.csv"):
        assert audit.read(path) == audit.read(audit.NOTES / path.name)
    with pytest.raises(FileExistsError):
        audit.main()
    fragments = list(sentences())
    assert {r["id"] for r in fragments} == ids
    assert len({(r["lang"], r["text"]) for r in fragments}) == 102


def test_reversal_changes_only_observation():
    from experiments.africomet_audit import examples, parts

    rows = list(examples())
    full = [r for r in rows if r["part"] == "full"]
    assert len({r["id"] for r in rows}) == 2304
    assert Counter(r["lang"] for r in full) == {"sw": 16, "ha": 16, "yo": 16}
    indexed = {r["mt"]: r for r in full}
    for r in full:
        flipped = indexed[r["wrong"]]
        assert flipped["visible"] != r["visible"]
        assert flipped["wrong"] == r["mt"]
        for field in ("src", "mt"):
            a, b = parts(r[field]), parts(flipped[field])
            assert {k for k in a if a[k] != b[k]} == {"cue"}
    with open("reports/evidence/dec31/language/africomet-distinct.csv") as f:
        scores = {r["id"]: r for r in csv.DictReader(f) if r["part"] == "full"}
    assert len(scores) == len(full)
    for r in full:
        assert all(scores[r["id"]][k] == r[k] for k in ("src", "mt", "wrong"))
    assert sum(float(r["score"]) > float(r["foil"]) for r in scores.values()) == 25


def test_visibility_preferences_are_paired():
    import pandas as pd

    from experiments.visibility_review import pair_scores

    table = pd.read_csv("reports/evidence/dec31/language/africomet-distinct.csv")
    pairs = pair_scores(table)
    assert pairs.result.value_counts().to_dict() == {
        "both faithful": 2,
        "both reversed": 1,
        "always seen": 6,
        "always missed": 15,
    }
    full = table[table.part == "full"]
    with pytest.raises(ValueError):
        pair_scores(full.iloc[1:])


def test_full_observer_panel_is_matched_and_covers_the_review():
    from experiments.africomet_audit import examples

    rows = list(examples(observer_panel=True))
    assert Counter(r["lang"] for r in rows) == {"sw": 192, "ha": 192, "yo": 192}
    assert {r["query"] for r in rows} == {"observer"}
    assert {r["part"] for r in rows} == {"full"}
    by_id = {r["id"]: r for r in rows}
    assert len(by_id) == 576
    observed = [
        r for r in examples() if r["part"] == "full" and r["query"] == "observer"
    ]
    assert len(observed) == 12
    assert all(by_id[r["id"]] == r for r in observed)


def test_published_full_observer_results_align_with_rendered_histories():
    import pandas as pd

    from experiments.africomet_audit import examples
    from experiments.visibility_review import pair_scores

    root = Path("reports/evidence/dec31/language")
    scored = pd.read_csv(root / "observer-scores.csv")
    prompts = pd.DataFrame(examples(observer_panel=True))
    shared = ["id", "lang", "world", "query", "visible", "part"]
    complete = prompts.merge(scored, on=shared, validate="one_to_one")
    assert len(complete) == len(scored) == len(prompts) == 576
    paired = pair_scores(complete)
    reported = pd.read_csv(root / "observer-pairs.csv")
    pd.testing.assert_frame_equal(paired, reported.drop(columns="reviewed"))
    assert reported.reviewed.sum() == 6
    assert (reported.result == "both faithful").sum() == 8
    assert (complete.score > complete.foil).sum() == 295
