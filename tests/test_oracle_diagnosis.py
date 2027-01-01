from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from shared_computation.render import vocabulary
from shared_computation.splits import build_split


@pytest.fixture
def oracle(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import oracle_diagnosis

    return oracle_diagnosis


def test_repeated_worlds(oracle):
    rows = list(oracle.panels(30))
    dev = {w["world_id"]: w for w in build_split(30, "dev")}
    assert len(rows) == len({r["render_id"] for r in rows}) == 2880
    assert len({r["text"] for r in rows}) == 2880
    assert [r["prompt_checksum"] for r in rows] == [
        sha256(r["text"].encode()).hexdigest() for r in oracle.panels(30)
    ]
    worlds = {}
    for r in rows:
        base = dev[r["world_id"].removesuffix("-repeat")]
        assert len(base["variants"]["0"]["events"]) == 3
        assert base["initial"] == r["initial"]
        names, items, boxes = vocabulary(base, r["language"])
        obj = r["query_object"]

        def field(name, r=r):
            return r["text"][slice(*r["spans"][name])]

        assert field("query.item") == items[obj]
        for i, e in enumerate(r["events"], 1):
            assert field(f"event{i}.object") == items[e["object"]]
            assert field(f"event{i}.destination") == boxes[e["destination"]]
            assert field(f"event{i}.mover") == names[e["mover"]]
            cues = (
                oracle.SCREEN[r["language"]][1]
                if r["template"] == "display"
                else oracle.VISIBILITY["explicit"][r["language"]]
            )
            assert field(f"event{i}.visibility") == cues[e["visible"]]
        for code, box in r["code_to_index"].items():
            assert f"{code}: {boxes[box]}" in r["text"]
        assert set(r["route"]) == {0, 1, 2}
        early, other, late = map(int, r["flags"])
        assert [e["visible"] for e in r["events"] if e["object"] == obj] == [
            early,
            late,
        ]
        assert r["events"][r["distractor_index"] - 1]["visible"] == other
        assert (
            r["code_to_index"][r["gold"]]
            == r["route"][2 if late or r["query"] == "physical" else early]
        )
        if r["query"] == "physical":
            assert other and not early
        matched = r["events"], r["gold"], r["code_to_index"], r["oracle_codes"]
        assert (
            worlds.setdefault((r["world_id"], r["flags"], r["query"]), matched)
            == matched
        )
    assert len(worlds) == 480
    sample = [
        r
        for r in rows
        if r["template"] == "observer"
        and r["language"] == "en"
        and r["query"] == "location"
    ]
    assert Counter(r["distractor_index"] for r in sample) == {1: 128, 2: 128, 3: 128}
    for flags in {r["flags"] for r in sample}:
        assert Counter(
            r["gold"] for r in sample if r["flags"] == flags
        ) == dict.fromkeys("GHIJKL", 8)


def test_diagnostic_accounting(oracle):
    # Synthetic observer uses the global cue while the display tracks item updates.
    saved = []
    for r in oracle.panels(30):
        pred = (
            r["oracle_codes"]["global_visibility"]
            if r["template"] == "observer" and r["query"] == "location"
            else r["gold"]
        )
        saved.append(
            dict(
                r, pred=pred, correct=pred == r["gold"], top_correct=False, outside=0.1
            )
        )
    report = oracle.summarize(saved)
    observer = report["en_observer_location"]
    assert observer["correct"] == 240
    assert observer["pair_counts"]["late_changed"] == {
        "n": 192,
        "both": 48,
        "preserved": 144,
    }
    assert observer["distractor_seen_minus_missed"]["0"]["ci95"] == [-1, -1]
    expected = observer["disagreements"]["global_visibility_vs_observed"]
    assert expected["n"] == expected["left_only"] == 144
    assert observer["disagreements"]["global_visibility_vs_recency"]["n"] == 48
    assert observer["disagreements"]["last_any_vs_observed"]["n"] == 80
    assert report["en_display_minus_observer_location"]["left_only"] == 144
    display = report["zh_display_location"]["pair_counts"]
    assert display["early_changed"] == {"n": 96, "both": 96, "preserved": 0}
    assert display["early_unchanged"] == {"n": 96, "both": 96, "preserved": 96}
    assert display["distractor_unchanged"] == {"n": 192, "both": 192, "preserved": 192}
    with pytest.raises(ValueError, match="Missing"):
        oracle.summarize(saved[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        oracle.summarize([saved[0], saved[0]])
    with pytest.raises(ValueError, match="Unexpected"):
        oracle.summarize([dict(saved[0], prompt_checksum="corrupt")])
