"""Small regressions for the independent multilingual factorial recount."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import audit_binding_raw

    return audit_binding_raw


def test_identical_flip_sets_can_have_different_errors(audit):
    clean = np.array(list("AAAAA"))
    edits = np.array([list(x) for x in ("BBBAA", "BCBAA", "BCAAA")])
    result = audit.intersections(clean, edits, np.array(list("CBAAA")))
    assert result == {
        "changed_any": 3,
        "changed_all": 2,
        "changed_all_same_letter": 1,
        "three_agree": 3,
        "four_agree": 2,
        "changed_all_four_same_letter": 0,
    }


def test_paired_strict_matches_both_visibility_directions(audit):
    rows = []
    for visible, q in product((False, True), audit.QUERIES):
        control = q == "unrelated"
        gold = "C" if control else ("B" if visible else "A")
        # For the missed case, the counterfactual wins by option order only.
        values = (
            [0.0, 0.0, 1.0]
            if control
            else ([1.0, 0.0, 0.0] if visible else [0.0, 1.0, 1.0])
        )
        pred = "C" if control else ("A" if visible else "B")
        rows.append(
            {
                "world_id": "w",
                "arm": "en",
                "codes": list("ABC"),
                "donor": "d",
                "visible": visible,
                "query": q,
                "prompt_checksum": "digest",
                "gold": gold,
                "logits": values,
                "correct": control,
                "pred": pred,
                "margin": 1 if control else -1,
            }
        )
    prompts = {audit.key(r): r for r in rows}
    _, (_, _, tie, cf) = audit.scores(rows[::-1], "en", prompts, {"w": "d"})
    assert tie[0, :, 0].tolist() == [True, False]
    assert cf.tolist() == [[[False, True], [True, True]]]
    with pytest.raises(ValueError, match="duplicated"):
        audit.scores([*rows, rows[0]], "en", prompts, {"w": "d"})
    with pytest.raises(ValueError, match="Record mismatch"):
        audit.scores(rows, "en", prompts, {"w": "other"})


def test_donor_assignment_and_query_invariance(audit):
    axes = {"projected": {"donor-en": torch.tensor([[[1.0, 0.0], [0.0, 2.0]]])}}
    row = {
        "before": [0.0, 0.0],
        "shift": [0.0, 2.0],
        "norm": 2.0,
        "donor": "donor-000",
        "visible": False,
    }
    audit.projections([row, row], "en", axes, None, None)
    with pytest.raises(ValueError, match="across questions"):
        audit.projections([row, {**row, "shift": [1.0, 0.0]}], "en", axes, None, None)
    wrong = {**row, "visible": True}
    with pytest.raises(AssertionError):
        audit.projections([wrong, wrong], "en", axes, None, None)


def test_rebuild_uses_the_archived_options(audit):
    text = "Pauline a mis la bille dans arbre. Pascal regarde la bille.\nS: poisson   T: arbre   U: oiseau"

    def span(s):
        return text.index(s), text.index(s) + len(s)

    original = {
        "text": text,
        "spans": {
            "obj1": span("la bille"),
            "observer": span("Pascal"),
            "destination": span("arbre"),
        },
        "code_to_index": {"S": 2, "T": 0, "U": 1},
    }
    actual = audit.expected_text(original, {"obj1": "la perle"}, "Théo", 1)
    assert (
        actual
        == "Pauline a mis la perle dans oiseau. Théo regarde la perle.\nS: poisson   T: arbre   U: oiseau"
    )


@pytest.mark.parametrize(
    ("target", "pearl"), [("en", "the pearl"), ("fr", "la perle"), ("zh", "珍珠")]
)
def test_full_panel_against_language_specific_anchors(audit, target, pearl):
    from shared_computation import holdout, translated_binding

    pools, links = holdout.panel(93)
    parents = pools["recipient"]
    old_rows = [
        holdout.render(w, target, q, v)
        for w, v, q in product(parents, (False, True), audit.QUERIES)
    ]
    parent = parents, links, old_rows
    new = translated_binding.panel(target)
    actual, _ = audit.panel_check(new, parent, target)
    assert len(actual) == 3072
    # A translated noun can have a valid updated hash but the wrong identity.
    r = next(r for r in new[2] if pearl in r["text"])
    r["text"] = r["text"].replace(pearl, "BROKEN")
    r["prompt_checksum"] = audit.sha(r["text"].encode())
    with pytest.raises(ValueError, match="Prompt changed"):
        audit.panel_check(new, parent, target)
    with pytest.raises(ValueError, match="Wrong parent translation"):
        audit.panel_check(new, parent, "en" if target != "en" else "zh")


@pytest.mark.parametrize("target", ["en", "fr", "zh"])
def test_same_and_random_arms_use_recipient_language(audit, target):
    axes = {
        "projected": {
            f"donor-{lang}": torch.tensor([[[float(i), 0.0], [0.0, float(2 * i)]]])
            for i, lang in enumerate(("en", "fr", "zh"), 1)
        }
    }
    scale = float(("en", "fr", "zh").index(target) + 1)
    row = {
        "before": [0.0, 0.0],
        "shift": [scale, 0.0],
        "norm": scale,
        "donor": "donor-000",
        "visible": False,
    }
    audit.projections([row, row], "same", axes, None, None, target)
    other = "en" if target != "en" else "fr"
    with pytest.raises(AssertionError):
        audit.projections([row, row], "same", axes, None, None, other)
    local = {**row, "shift": [0.0, scale * 2], "norm": scale * 2}
    ref, norm = audit.projections([local, local], target, axes, None, None, target)
    random = {**local, "shift": [0.0, 0.0]}
    audit.projections([random, random], "random", axes, ref, norm, target)
    with pytest.raises(AssertionError):
        audit.projections([random, random], "random", axes, ref, norm + 1, target)
