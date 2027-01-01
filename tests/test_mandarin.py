from collections import Counter

from shared_computation.mandarin import histories, single, two


def test_cues_and_layouts():
    data = list(two(30))
    assert len({r["render_id"] for r in data}) == len(data) == 1920
    assert set(
        Counter((w["changed_event"], w["together"]) for w in histories(30)).values()
    ) == {12}
    gold = {}
    for r in data:
        k = r["world_id"], r["visible"]
        assert gold.setdefault(k, r["gold"]) == r["gold"]
        a, b = r["spans"]["visibility"]
        assert r["text"][a:b] in ("看见了", "没看见", "看到了", "没有看到")
        a, b = r["spans"]["query.item"]
        assert r["text"][a:b] == r["text"][slice(*r["spans"]["object"])]
    assert all(v != gold[w, not flag] for (w, flag), v in gold.items())


def test_single():
    _, matches, rows = single(30)
    assert len(matches) == 56 and len({r["render_id"] for r in rows}) == 2240
    for r in rows:
        if r["template"].endswith("echo"):
            assert "没看到" in r["text"] and "有没有看到" in r["text"]
