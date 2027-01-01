from shared_computation.cues import generate, summarize


def test_two_event_factorial():
    rows = list(generate(30))
    originals = {}
    assert len({r["render_id"] for r in rows}) == 4608
    for r in rows:
        key = (r["language"], r["world_id"], r["visible"], r["other_visible"])
        if not (r["named"] or r["hint"]):
            originals[key] = r
        base = originals[key]
        for role, (a, b) in base["spans"].items():
            i, j = r["spans"][role]
            assert base["text"][a:b] == r["text"][i:j]
        if r["named"]:
            for t in (1, 2):
                start, end = r["spans"][f"event{t}.object"]
                a, b = r["spans"][f"event{t}.cue_item"]
                assert r["text"][a:b] == r["text"][start:end]
        assert r["gold"] == base["gold"]
        r["pred"] = r["gold"]
        r["correct"] = True
    table = summarize(rows)
    assert (
        len(table) == 24 and (table.both == 96).all() and (table.other_flips == 0).all()
    )
