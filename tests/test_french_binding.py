from collections import Counter
from itertools import product

import pytest

from shared_computation import french_binding as fb
from shared_computation import holdout


def test_crossed_design_keeps_controls_and_options():
    parents, links = holdout.panel(93)
    worlds, matches, rows = fb.panel()
    assert len({r["text"] for r in rows}) == len(rows) == 3072
    assert len(set(matches.values())) == 48
    assert len(worlds) == len(matches) == 768
    assert Counter(w["parent"] for w in worlds) == Counter(
        {w["world_id"]: 16 for w in parents["recipient"][48:]}
    )
    for j, w in enumerate(worlds):
        k = int(w["parent"][-3:])
        p = parents["recipient"][k]
        d = parents["donor"][k]
        assert matches[w["world_id"]] == links[w["parent"]] == d["world_id"]
        for field in ("agents", "objects", "codes", "locations"):
            assert not set(w[field]) & set(d[field])
        for field in ("choice_order", "initial", "mention_order", "codes", "locations"):
            assert w[field] == p[field]
        e = p["variants"]["0"]["events"][0]
        m, o = e["mover"], e["object"]
        f = w["factors"]
        assert w["agents"][m] == p["agents"][m]
        assert (w["agents"][1 - m] != p["agents"][1 - m]) == f["observer"]
        for item, field in [(o, "moved"), (1 - o, "stationary")]:
            assert (w["objects"][item] != p["objects"][item]) == f[field]
        x, y = w["initial"][o], w["initial"][1 - o]
        dest = y if f["shared"] else 3 - x - y
        for row, (v, q) in zip(
            rows[j * 4 : j * 4 + 4], product((False, True), fb.QUERIES), strict=True
        ):
            expected = y if q == "unrelated" else (dest if v else x)
            assert row["code_to_index"][row["gold"]] == expected
            assert row["visible"] == v and row["query"] == q
            for k, idx in [("object", o), ("item", o if q == "observer" else 1 - o)]:
                noun = w["objects"][idx]
                assert (
                    row["text"][slice(*row["spans"][k])]
                    == (holdout.ITEMS["fr"] + ["la perle"])[noun]
                )
            if (
                not any([f["moved"], f["stationary"], f["observer"]])
                and dest == e["destination"]
            ):
                assert row["text"] == holdout.render(p, "fr", q, v)["text"]


def test_no_donor_or_locked_recipient():
    pools, _ = holdout.panel(93)
    for w in (pools["donor"][48], {**pools["recipient"][48], "split": "test"}):
        with pytest.raises(ValueError):
            fb.change(w, True, True, True, True)
