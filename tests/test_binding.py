from collections import Counter
from hashlib import sha256

import pytest

from shared_computation.binding import development_panel, leakage
from shared_computation.render import vocabulary


def test_binding():
    original = {}
    for target in (1, 2):
        worlds, matches, rows = development_panel(30, target)
        lookup = {w["world_id"]: w for w in worlds}
        assert len(lookup) == 48
        assert len({r["render_id"] for r in rows}) == 48 * 3 * 2 * 4
        assert Counter(w["base_visible"] for w in worlds) == {True: 24, False: 24}
        for w in worlds:
            assert w["split"] == "dev"
            d = lookup[matches[w["world_id"]]]
            assert d["base_visible"] == w["base_visible"]
            for field in ("agents", "objects", "locations", "codes"):
                assert set(d[field]).isdisjoint(w[field])
            v = w["base_visible"]
            seq = w["variants"][str(int(v))]["events"]
            edit = w["variants"][str(int(not v))]["events"]
            assert seq[0]["mover"] == seq[1]["mover"]
            assert seq[0]["object"] != seq[1]["object"]
            assert seq[0]["visible"] != seq[1]["visible"]
            assert seq[2 - target] == edit[2 - target]
            assert seq[target - 1] == dict(edit[target - 1], visible=v)
            assert original.setdefault(w["base_world_id"], seq) == seq
        for r in rows:
            w = lookup[r["world_id"]]
            events = w["variants"][str(int(r["visible"]))]["events"]
            e = events[target - 1]
            assert r["spans"]["visibility"] == r["spans"][f"event{target}.visibility"]
            assert r["prompt_checksum"] == sha256(r["text"].encode()).hexdigest()
            q = r["query"]
            asked = events[2 - target] if q == "unrelated" else e
            o = asked["object"]
            assert r["query_object"] == o
            i, j = r["spans"]["query.item"]
            assert r["text"][i:j] == vocabulary(w, r["language"])[1][o]
            dest = (
                asked["destination"]
                if q in ("mover", "physical") or asked["visible"]
                else w["initial"][o]
            )
            assert r["code_to_index"][r["gold"]] == dest
            if q == "unrelated":
                assert r["gold"] != w["wrong_edit_code"]
    with pytest.raises(ValueError):
        development_panel(30, 0)


def test_leakage():
    worlds, _, rows = development_panel(30, 1)
    w = worlds[0]
    records = [
        {
            **r,
            "pred": w["wrong_edit_code"]
            if r["base_visible"] == r["visible"]
            else r["gold"],
            "clean": r["gold"],
            "donor_ok": True,
        }
        for r in rows
        if r["world_id"] == w["world_id"] and r["language"] == "fr"
    ]
    results = leakage(records, worlds)
    assert results["opposite"]["eligible_wrong_edit"] == 1
    assert results["matching"]["changed"] == 0
    with pytest.raises(ValueError):
        leakage(records + records, worlds)
