from collections import Counter
from itertools import product
from pathlib import Path

import pytest
import torch

from shared_computation import holdout as data
from shared_computation.selective import QUERIES


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import qwen_holdout

    return qwen_holdout


def test_new_independent_pairs():
    pools, matches = data.panel()
    assert data.panel() == (pools, matches)
    assert data.panel(94) != data.panel()
    for side in pools.values():
        for lang in data.LANGS:
            counts = Counter()
            for w in side:
                e = w["variants"]["0"]["events"][0]
                origin = w["initial"][e["object"]]
                destination = e["destination"]
                for visible, q in product((False, True), QUERIES):
                    r = data.render(w, lang, q, visible)
                    gold = destination if visible or q != "observer" else origin
                    if q == "unrelated":
                        gold = w["initial"][1 - e["object"]]
                    assert r["code_to_index"][r["gold"]] == gold
                    if q == "observer":
                        counts[r["gold"], visible] += 1
                    span = lambda key, r=r: r["text"][slice(*r["spans"][key])]
                    assert span("visibility") == data.CUES[lang][int(visible)]
                    assert (
                        span("destination")
                        == data.BOXES[lang][w["locations"][destination]]
                    )
                    assert (
                        span("observer")
                        == data.NAMES[lang][w["agents"][1 - e["mover"]]]
                    )
            assert set(counts.values()) == {16} and len(counts) == 12
    a, b = list(matches)[:2]
    with pytest.raises(ValueError, match="distinct"):
        data.validate(pools, {**matches, a: matches[b]})
    pools["recipient"][0]["split"] = "test"
    with pytest.raises(ValueError, match="panel"):
        data.validate(pools, matches)


@pytest.mark.parametrize("key", ["codes", "locations", "objects", "agents"])
def test_payload_leak_is_fatal(key):
    pools, links = data.panel()
    pools["recipient"][0][key][0] = pools["donor"][0][key][0]
    with pytest.raises(ValueError, match="leakage"):
        data.validate(pools, links)


def test_no_system_or_embedded_user_delimiter(study):
    class Mock:
        def decode(self, ids, **_):
            return ids

    text = "Où se trouve la bille ?"
    chat = "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
    study.verify_chat(Mock(), {"text": text, "ids": chat})
    with pytest.raises(ValueError):
        study.verify_chat(
            Mock(),
            {
                "text": text,
                "ids": "<|im_start|>system\nYou are helpful.<|im_end|>\n" + chat,
            },
        )


@pytest.mark.parametrize("target", data.LANGS)
def test_foreign_only_isometric_sites(study, target):
    fits = {
        l: torch.randn(64, 2, 5 if l == "fr" else 4, 21)
        for l in data.LANGS
        if l != target
    }
    with pytest.raises(ValueError, match="two other"):
        study.foreign_fit(target, {**fits, target: None})
    axes, fixed = study.foreign_fit(target, fits)
    chart = study.chart(axes, target)
    before = torch.randn(8, len(chart[0]), 21)
    donor = torch.randn(8, 4)
    edit = lambda arm: study.intervention(
        arm, before, donor, axes, target, fixed.repeat(8, 1), 20
    )
    dx = edit("opposite")
    torch.testing.assert_close(study.coordinates(before + dx, chart), donor)
    torch.testing.assert_close(edit("random").norm(dim=-1), dx.norm(dim=-1))
    torch.testing.assert_close(edit("reverse"), -dx)
    assert torch.equal(edit("identity"), torch.zeros_like(dx))
    torch.testing.assert_close(
        study.coordinates(edit("fixed"), chart), fixed.repeat(8, 1)
    )


def synthetic(study, arm, donor_error=None):
    """Three-choice predictions with one clean tie and one edited tie."""
    import pandas as pd

    rows = []
    for i, visible, q in product(range(96), (False, True), QUERIES):
        observer = q == "observer"
        clean_tie = observer and i == 5 and not visible
        logits = [1.0, int(clean_tie), 0.0]
        edited = (
            [0.0, 1.0, 0.0]
            if observer and arm in ("fixed", "opposite")
            else logits.copy()
        )
        if arm == "opposite" and observer and i == 2 and visible:
            edited[2] = 1.0
        if arm == "opposite" and q == "mover" and i == 3 and visible:
            edited = [0.0, 1.0, 0.0]
        rows.append(
            {
                "world_id": i,
                "visible": visible,
                "query": q,
                "render_id": f"{i}-{visible}-{q}",
                "prompt_checksum": str(i),
                "donor": i + 96,
                "codes": ["S", "T", "U"],
                "gold": "S",
                "cf_gold": "T" if observer else "S",
                "clean_margin": 1.0 - int(clean_tie),
                "clean_logits": logits,
                "clean": "S",
                "recipient_pair_ok": i != 5,
                "pred": "STU"[edited.index(max(edited))],
                "logits": edited,
                "margin": edited[0] - max(edited[1:]),
                "donor_ok": i != donor_error,
                "donor_copy": False,
                "outside": 0.0,
                "patch_norm": 1.0,
                "margin_shift": 0.0,
            }
        )
    return pd.DataFrame(rows)


def test_ties_strict_and_matched_clusters(study):
    import holdout_report as report

    groups = {}
    for s, t, a in study.PLAN:
        if t == "en" and s != "zh":
            groups[s, t, a] = report.group(synthetic(study, a, int(s == "fr")))
    row = report.stats_for("fr", "en", groups)[0]
    assert row["n"] == 192 and row["clean_pairs"] == 95
    assert (
        row["eligible"] == 187 and row["clusters"] == 94 and row["pair_eligible"] == 186
    )
    assert row["wins"] == 186 and row["ties"] == 1 and row["joint"] == 185
    assert row["all_wins"] == 191 and row["all_ties"] == 1
    assert row["screen"]
    groups["fr", "en", "reverse"][1].loc[0, "donor"] = 333
    with pytest.raises(ValueError, match="Changed recipient"):
        report.stats_for("fr", "en", groups)


def test_independent_audit_detects_recipient_leak_and_wrong_fixed(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from audit_qwen_holdout import verify_axes

    matrices = {
        f"{role}-{l}": torch.zeros(96, 2, 4)
        for role in ("recipient", "donor")
        for l in data.LANGS
    }
    matrices.update({f"fit-{l}": torch.zeros(64, 2, 4) for l in ("en", "fr")})
    matrices["fit-fr"][:, 1] = 2
    state = {
        "recipient": "zh",
        "sources": ["fr", "en"],
        "lines": torch.eye(4),
        "fixed": torch.ones(4),
        "projected": matrices,
    }
    path = tmp_path / "zh-axes.pt"
    torch.save(state, path)
    verify_axes(tmp_path, "zh")
    matrices["fit-zh"] = torch.zeros(64, 2, 4)
    torch.save(state, path)
    with pytest.raises(ValueError, match="leaked"):
        verify_axes(tmp_path, "zh")
    del matrices["fit-zh"]
    state["fixed"][0] = 3
    torch.save(state, path)
    with pytest.raises(AssertionError):
        verify_axes(tmp_path, "zh")


def test_pilot_calibration_and_heldout_vocabularies_disjoint(study):
    import calibration

    from shared_computation import render

    for lang in data.LANGS:
        prior_names = set(render.NAMES[lang].split() + calibration.NAMES[lang].split())
        prior_items = set(
            render.OBJECTS[lang].split("|") + calibration.OBJECTS[lang].split("|")
        )
        assert prior_names.isdisjoint(data.NAMES[lang])
        assert prior_items.isdisjoint(data.ITEMS[lang])
        assert len(data.BOXES[lang]) == 6
        assert data.CUES[lang] != render.VISIBILITY["explicit"][lang]
    assert data.ITEMS["fr"][9] == "le gobelet à dés"
    assert data.BOXES["fr"][0] == "la boîte marquée d’une étoile"


def test_empty_intersection_and_control_threshold(study):
    import holdout_report as report

    groups = {
        ("en", "en", a): report.group(synthetic(study, a))
        for a in (*study.ARMS, "fixed", "identity")
    }
    assert report.stats_for("en", "en", groups)[0]["screen"]
    groups["en", "en", "opposite"][0]["unrelated_stable"] = 172
    assert not report.stats_for("en", "en", groups)[0]["screen"]
    for _, obs in groups.values():
        obs["donor_ok"] = False
    row = report.stats_for("en", "en", groups)[0]
    assert row["eligible"] == 0 and row["wins"] == 0 and not row["screen"]
