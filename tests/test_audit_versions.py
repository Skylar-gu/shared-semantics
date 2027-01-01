"""Protect old run hashes while making corrected palettes the default."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import calibration

    return calibration


def test_replay_preserves_original_and_checks_new_colors(calibration, tmp_path):
    c = calibration
    old = c.challenge(version=1)
    new = c.challenge()
    assert (
        c.digest(old)
        == "e87661afaa5c16bc4cc089f73f68db3f01e524c7b3a7d919448e0f46e03b8b68"
    )
    assert c.digest(new) != c.digest(old)
    assert new[:2] == old[:2]
    for v in (old, new):
        (tmp_path / "manifest.json").write_text(
            json.dumps({"inputs": {"panels": {"fresh": c.digest(v)}}})
        )
        assert c.replay_challenge(tmp_path) == v
    (tmp_path / "manifest.json").write_text(
        json.dumps({"inputs": {"panels": {"fresh": "invalid"}}})
    )
    with pytest.raises(ValueError):
        c.replay_challenge(tmp_path)
    for r, s in zip(old[2], new[2], strict=True):
        assert r["render_id"] == s["render_id"] and r["gold"] == s["gold"]
        if s["language"] != "fr":
            assert r == s
            continue
        assert "la boîte marine" not in s["text"]
        text = s["text"]
        assert "la boîte bleu" not in text.replace("la boîte bleu marine", "")
        assert text[slice(*s["spans"]["visibility"])] == (
            "voit" if s["visible"] else "ne voit pas"
        )
    assert all(
        any("la boîte " + color in r["text"] for r in new[2])
        for color in c.V2_COLORS["fr"]
    )


def test_refuse_split_multiword_color(calibration, monkeypatch):
    c = calibration
    monkeypatch.setitem(c.V2_COLORS, "fr", tuple(c.COLORS["fr"].split()))
    with pytest.raises(ValueError, match="six distinct"):
        c.challenge()
    with pytest.raises(ValueError, match="version"):
        c.challenge(version=3)


def test_reversed_polarity_keeps_ground_truth(calibration):
    from polarity import panel

    data = list(panel())
    assert len(data) == 2352
    for language, negative, positive in (
        ("en", "misses", "does not miss"),
        ("fr", "rate", "ne rate pas"),
        ("zh", "错过了", "没有错过"),
    ):
        subset = [r for r in data if r["language"] == language]
        original = {
            (r["world_id"], r["visible"]): r["gold"]
            for r in subset
            if r["form"] == "original"
        }
        reverse = [r for r in subset if r["form"] == "reversed"]
        assert len(reverse) == 112 and len(original) == 112
        for row in reverse:
            assert (positive if row["visible"] else negative) in row["text"]
            assert (
                original[row["world_id"], row["visible"]]
                == row["gold"]
                != original[row["world_id"], not row["visible"]]
            )
