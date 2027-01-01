from shared_computation.diagnose import prompts
from shared_computation.generate import pilot


def test_paired_prompts():
    old = {r["render_id"]: r for r in pilot(30)}
    rows = list(prompts(30))
    assert len({r["render_id"] for r in rows}) == 3456
    for r in rows:
        base = old[r["render_id"].rsplit("-", 1)[0]]
        assert (r["gold"], r["codes"]) == (base["gold"], base["codes"])
        assert r["text"] != base["text"]
        if r["template"] == "handoff":
            assert r["event_index"] == 2


def test_development_alignment():
    import pytest

    from shared_computation.clause import align, development_panel

    worlds, matches, rows = development_panel(30)
    assert all(w["split"] == "dev" for w in worlds)
    assert len(rows) == len(worlds) * 24
    assert len({r["render_id"] for r in rows}) == len(rows)
    assert all(matches[matches[w["world_id"]]] == w["world_id"] for w in worlds)
    assert all(set(w["codes"]) <= set("GHIJKL") for w in worlds)
    batch = [
        {"positions": {"event_end": 8, "visibility": 5}},
        {"positions": {"event_end": 9, "visibility": 6}},
    ]
    assert len(align(batch)) == 4
    batch[0]["positions"]["visibility"] = 4
    with pytest.raises(ValueError):
        align(batch)
