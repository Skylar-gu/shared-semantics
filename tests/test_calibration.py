from pathlib import Path

import pytest


def test_challenge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from calibration import challenge, development_panel, passes, summarize

    original = development_panel(30)
    worlds, matches, rows = challenge()
    assert (
        len(rows) == 1344 and len(matches) == 56 and development_panel(30) == original
    )
    assert {w["split"] for w in worlds} == {"dev"}
    assert all(r["gold"] in "MNOPQR" for r in rows)
    ids = {
        (r["world_id"], r["language"], r["visible"], r["query"]): r["gold"]
        for r in rows
    }
    answers = []
    for r in rows:
        if r["language"] != "zh":
            continue
        cf = ids[r["world_id"], "zh", not r["visible"], r["query"]]
        answers.append(
            dict(
                r, clean=r["gold"], cf_gold=cf, donor_ok=True, pred=cf, donor_copy=False
            )
        )
    result = summarize(answers)
    assert result["hits"] == 112 and passes(result) and not passes(result, [result])
    result["preserved"]["unrelated"] = 100
    assert not passes(result)
    with pytest.raises(ValueError):
        summarize(answers[:-1])


def test_transport_math(monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from transport import coordinates, expand, fit_maps, mapping_panel, projection

    gen = torch.Generator().manual_seed(103)
    z = torch.randn(11, 4, generator=gen)
    for lang, length in [("en", 4), ("fr", 5), ("zh", 4)]:
        u = torch.nn.functional.normalize(
            torch.randn(length, 18, generator=gen), dim=-1
        )
        chart = projection(u, lang)
        x = expand(z, chart)
        assert torch.allclose(coordinates(x, chart), z, atol=1e-5)
        assert torch.allclose(x.norm(), z.norm())
    records = mapping_panel(["en", "zh"])
    ids = [k for k in records[1] for _ in range(2)]
    x = torch.randn(len(ids), 4, generator=gen)
    maps = fit_maps({"en": x, "zh": x.flip(1)}, ids)
    assert maps["en", "zh"]["error"] < 1e-5
    with pytest.raises(ValueError):
        fit_maps({"en": x, "zh": x}, ["test-30-1-0000"] * len(ids))


def test_matched_transport_gap(monkeypatch):
    import pandas as pd

    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from transport_report import bootstrap, match

    rows = [
        {
            "world_id": f"w{i}",
            "donor": f"w{i ^ 1}",
            "visible": v,
            "query": "observer",
            "clean": "A",
            "gold": "A",
            "cf_gold": "B",
            "pred": "B",
            "prompt_checksum": str(i),
            "donor_ok": True,
        }
        for i in range(4)
        for v in (False, True)
    ]
    within = pd.DataFrame(rows)
    cross = within.copy()
    cross.loc[0, "donor_ok"] = False
    cross.loc[1, "pred"] = "A"
    pairs = match(within, cross)
    stats = bootstrap(pairs[pairs.eligible])
    assert stats["n"] == 7 and stats["clusters"] == 2 and stats["gap"] == 1 / 7
    assert bootstrap(pairs)["gap"] == 0.125
    with pytest.raises(ValueError):
        match(within, cross.iloc[1:])
