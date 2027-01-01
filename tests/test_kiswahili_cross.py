from pathlib import Path


def test_cross_alignment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from kiswahili import panels as prior
    from kiswahili_cross import paired, panels

    rows = panels()
    assert len(rows) == len({r["render_id"] for r in rows}) == 3072
    reference = {
        (r["world_id"], r["query"], r["visible"]): r["text"]
        for r in prior(30)
        if r["template"] == "original-en"
    }
    for r in rows:
        t = r["text"]
        key = r["world_id"], r["query"], r["visible"]
        if key in reference and r["template"] == "sw-sw":
            assert t == reference[key]
        if r["query"] != "physical":
            role = "mover" if r["query"] == "mover" else "observer"
            assert t[slice(*r["spans"][role])] == t[slice(*r["spans"]["query.agent"])]
        r["correct"] = r["query_language"] == "en" or r["visible"]
    assert paired(rows)["observer"]["sw-sw to sw-en"]["gain"] == 96
