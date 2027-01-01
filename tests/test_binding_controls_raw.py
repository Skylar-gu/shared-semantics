"""Regression tests for the independently reconstructed six-form study."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest

from shared_computation import binding_controls as design
from shared_computation import holdout


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import audit_binding_controls

    return audit_binding_controls


def archive(lang):
    pools, links = holdout.panel(93)
    parents = pools["recipient"]
    old_rows = [
        holdout.render(w, lang, q, v)
        for w, v, q in product(parents, (False, True), design.QUERIES)
    ]
    return parents, links, old_rows


@pytest.mark.parametrize(
    ("lang", "form"), [("en", "facts"), ("fr", "empty_first"), ("zh", "empty_last")]
)
def test_panel_rebuild_rejects_copied_text_even_with_new_hash(audit, lang, form):
    parent = archive(lang)
    panel = design.panel(lang)
    rows = audit.check_panel(panel, parent, lang)
    assert len(rows) == 2304
    changed = next(p for p, _ in rows if p["world_id"].endswith(f"{form}-0"))
    original = next(p for p, _ in rows if p["world_id"].endswith("base-0"))
    changed.update(text=original["text"], prompt_checksum=original["prompt_checksum"])
    with pytest.raises(ValueError, match="Prompt mismatch"):
        audit.check_panel(panel, parent, lang)


def test_remapping_and_reordering_are_distinct(audit):
    p = {"codes": list("ABC"), "choice_order": [1, 2, 0]}
    assert audit.options(p, "letters", 48) == (list("CAB"), [1, 2, 0])
    assert audit.options(p, "order", 48) == (list("CAB"), [0, 1, 2])
    assert audit.options(p, "order", 49) == (list("BCA"), [2, 0, 1])
    panel = design.panel("fr")
    world = next(w for w in panel[0] if w["form"] == "letters")
    world["choice_order"] = world["choice_order"][::-1]
    with pytest.raises(ValueError, match="Invalid form or code order"):
        audit.check_panel(panel, archive("fr"), "fr")


def test_projection_sign_and_query_invariance(audit):
    vector = np.array([1.0, 2.0, 3.0, 4.0])
    rows = [
        {
            "visible": v,
            "before": [0.0] * 4,
            "shift": (-vector if v else vector).tolist(),
        }
        for v in (False, False, True, True)
    ]
    audit.signed_coordinates(rows, vector)
    with pytest.raises(AssertionError):
        audit.signed_coordinates(rows, -vector)
    rows[1]["before"][2] = 2.0
    with pytest.raises(ValueError, match="question-dependent"):
        audit.signed_coordinates(rows, vector)


def trial(prompt, letter):
    fields = ("world_id", "visible", "query", "render_id", "gold", "codes")
    logits = [float(code == letter) for code in prompt["codes"]]
    return {
        **{k: prompt[k] for k in fields},
        "logits": logits,
        "margin": 1.0 if letter == prompt["gold"] else -1.0,
        "pred": letter,
        "correct": letter == prompt["gold"],
    }


def test_recount_uses_locations_and_strict_counterfactual_wins(audit):
    panel = audit.check_panel(design.panel("en"), archive("en"), "en")
    clean, edited = [], []
    for p, origin in panel:
        clean.append(trial(p, p["gold"]))
        # Change every unrelated answer to the moved item's origin even where
        # that origin has a different letter from the matching base prompt.
        code = next(c for c, i in p["code_to_index"].items() if i == origin)
        edited.append(trial(p, code))
    results = audit.summarize(
        audit.score_rows(clean, panel), audit.score_rows(edited[::-1], panel)
    )
    assert np.all(results["same_change_base"] == 96)
    assert np.all(results["lost"] == 96)
    assert np.all(results["strict_target"] == 48)
    assert np.all(results["target_stable_ctrl"] == 0)
    # A first-max tie on the desired observer answer cannot count as strict.
    j = next(
        j
        for j, r in enumerate(edited)
        if r["visible"] and r["query"] == "observer" and r["pred"] == r["codes"][0]
    )
    r = edited[j]
    alt = next(k for k, c in enumerate(r["codes"]) if c not in (r["pred"], r["gold"]))
    r["logits"][alt] = 1.0
    result = audit.summarize(
        audit.score_rows(clean, panel), audit.score_rows(edited, panel)
    )
    assert result["strict_target"].sum() == 575
    assert result["edited_obs_ties"].sum() == 1
