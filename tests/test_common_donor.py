from pathlib import Path

import pandas as pd
import pytest
import torch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import common_donor

    return common_donor


def test_plan(study):
    assert len(set(study.PLAN)) == len(study.PLAN) == 36
    for s in study.LANGS:
        for t in study.LANGS:
            expected = study.LOCAL if s == t else study.DONOR
            assert {a for src, tgt, a in study.PLAN if (src, tgt) == (s, t)} == set(
                expected
            )


@pytest.mark.parametrize("recipient", ["en", "fr", "zh"])
@pytest.mark.parametrize("arm", ["same", "opposite"])
def test_absolute_single_state(study, recipient, arm):
    lines = torch.eye(4, 8)
    chart = study.chart(lines, recipient)
    source = "zh" if recipient == "en" else "en"
    clean = torch.arange(8 * len(chart[0])).float().reshape(1, -1, 8)
    before = study.coordinates(clean, chart)[0]
    value = torch.tensor([-3.0, 1.0, -5.0, 7.0])
    # Deliberately omit the unused donor variant.
    states = {
        source: {("D", arm == "opposite"): value},
        recipient: {("W", False): before},
    }
    z = study.delta(arm, states, source, recipient, {"W": "D"}, [("W", False)], None)
    dx = study.shift(z, chart, arm, 0)
    torch.testing.assert_close(dx, dx[:1].expand_as(dx))
    torch.testing.assert_close(study.coordinates(clean + dx[:1], chart)[0], value)
    torch.testing.assert_close(dx[0].norm(), (value - before).norm())
    if recipient == "fr":
        torch.testing.assert_close(dx[0, 2], dx[0, 3])
    noise = study.shift(z, chart, "random", 0)
    torch.testing.assert_close(noise.norm(dim=-1), dx.norm(dim=-1))
    torch.testing.assert_close(noise, noise[:1].expand_as(noise))


def test_fixed_is_pooled_and_sign_only(study):
    fits = {l: torch.zeros(64, 2, 4) for l in study.LANGS}
    template = torch.tensor([1.0, -2.0, 3.0, 4.0])
    for l, x in zip(study.LANGS, (3.0, 6.0, 12.0), strict=True):
        fits[l][:, 0] = 2
        fits[l][:, 1] = x * template + 2
    fixed = study.pooled(fits)
    torch.testing.assert_close(fixed, 7 * template)
    keys = [("W", False), ("V", True)]
    for lang in study.LANGS:
        z = study.delta("fixed", {}, lang, lang, {}, keys, fixed)
        torch.testing.assert_close(z, torch.stack([fixed, -fixed]))
        chart = study.chart(torch.eye(4, 8), lang)
        dx = study.shift(z, chart, "fixed", 0)
        torch.testing.assert_close(dx.flatten(1).norm(dim=1), fixed.norm().expand(8))
        torch.testing.assert_close(study.coordinates(dx[::4], chart), z)
    with pytest.raises(ValueError):
        study.pooled({**fits, "en": fits["en"][:63]})


def test_paired_contrast(study):
    raw = torch.arange(8).reshape(2, 4).float()
    states = {"en": {("D", False): raw[0], ("D", True): raw[1]}}
    z = study.delta(
        "contrast", states, "en", "zh", {"W": "D"}, [("W", False), ("W", True)], None
    )
    torch.testing.assert_close(z, torch.stack([raw[1] - raw[0], raw[0] - raw[1]]))


def test_paired_gap_uses_intersection_and_all_clusters(study):
    local = pd.DataFrame(
        [
            {
                "world_id": str(w),
                "donor": str(w ^ 1),
                "visible": v,
                "valid": w > 1,
                "clean": "P",
                "gold": "P",
                "cf_gold": "Q",
                "render_id": f"{w}/{v}",
                "prompt_checksum": "abc",
                "strict": True,
            }
            for w in range(56)
            for v in [False, True]
        ]
    )
    cross = local.copy()
    cross.loc[4, "valid"] = False
    cross["strict"] = False
    info = study.paired(local, cross)
    assert info["n"] == info["within"] == 107
    assert info["clusters"] == 28
    assert info["gap"] == info["lo"] == info["hi"] == info["upper95"] == 1
    cross.loc[0, "prompt_checksum"] = "changed"
    with pytest.raises(ValueError, match="Changed recipient"):
        study.paired(local, cross)
