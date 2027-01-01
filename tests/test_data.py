import hashlib
from collections import Counter

import pytest

from shared_computation.generate import donors, pilot, worlds
from shared_computation.render import VISIBILITY, render
from shared_computation.world import alternatives, answers, intervene, replay


def move(m=0, o=0, d=1, v=False):
    return {"mover": m, "object": o, "destination": d, "visible": v}


def test_factorial():
    for seen in [True, False]:
        for d in [1, 2]:
            hist = intervene([0, 2], [move()], 1, visible=seen, destination=d)
            assert hist[0]["B"] == [[0, 2], [0, 2]]
            assert hist[1]["W"] == [d, 2]
            assert hist[1]["B"] == [[d, 2], [d if seen else 0, 2]]
            assert hist[1]["V"] == [True, seen]
            assert hist[1]["last"] == [[1, 0], [int(seen), 0]]


def test_replay_preserves_controls():
    seq = [move(), move(1, 1, 1), move(0, 0, 2, True), move(0, 1, 0)]
    hist = replay([0, 2], seq)
    edited = intervene([0, 2], seq, 1, visible=True)
    assert edited[1] != hist[1]
    assert edited[2] != hist[2]
    assert edited[-1] == hist[-1]
    assert hist[-1]["last"] == [[3, 4], [3, 2]]
    assert answers(hist, seq)["observer"] == 1
    assert alternatives([0, 2], seq, 1, 1) == {
        "observed": 1,
        "recency": 0,
        "global_visibility": 0,
    }
    with pytest.raises(ValueError):
        intervene([0, 2], seq, 1, destination=0)
    with pytest.raises(ValueError):
        intervene([0, 2], seq, 0, visible=True)


def test_worlds():
    data = worlds(30)
    assert worlds(30) == data != worlds(31)
    unique = {
        (
            tuple(w["agents"]),
            tuple(w["initial"]),
            tuple(w["variants"]["0"]["events"][0].values()),
        )
        for w in data
    }
    assert len(unique) == len(data) == 96
    pairing = donors(30)
    by_id = {w["world_id"]: w for w in data}
    for key, other in pairing.items():
        assert pairing[other] == key
        a, b = by_id[key], by_id[other]
        for field in ("agents", "objects", "locations", "codes"):
            assert set(a[field]).isdisjoint(b[field])
        for vis in ("0", "1"):
            va, vb = a["variants"][vis], b["variants"][vis]
            for field in ("mover", "object", "visible"):
                assert va["events"][-1][field] == vb["events"][-1][field]


def test_prompts():
    prompts = pilot(30)
    assert (
        len(prompts)
        == len({r["render_id"] for r in prompts})
        == len({r["text"] for r in prompts})
        == 9216
    )
    worlds_by_id = {w["world_id"]: w for w in worlds(30)}
    counts = Counter()
    for r in prompts:
        w = worlds_by_id[r["world_id"]]
        v = w["variants"][str(int(r["visible"]))]
        assert r["prompt_checksum"] == hashlib.sha256(r["text"].encode()).hexdigest()
        assert r["choice_order"] == w["choice_order"]
        assert (
            r["codes"][r["choice_order"].index(v["answers"][r["query"]])] == r["gold"]
        )
        for start, end in r["spans"].values():
            assert 0 <= start < end <= len(r["text"])
        i, j = r["spans"]["visibility"]
        assert r["text"][i:j] == VISIBILITY[r["template"]][r["language"]][r["visible"]]
        if r["query"] == "observer":
            counts[r["visible"], r["language"], r["template"], r["gold"]] += 1
    assert len(counts) == 72 and set(counts.values()) == {16}


def test_mixed_and_history():
    w = worlds(23, moves=2)[0]
    for vis in (True, False):
        r = render(w, "fr", "explicit", "last", vis, "zh")
        assert "event1.visibility" in r["spans"]
        assert "event2.visibility" in r["spans"]
        assert "最后" in r["text"]
        assert (
            r["code_to_index"][r["gold"]]
            == w["variants"][str(int(vis))]["answers"]["last"]
        )
