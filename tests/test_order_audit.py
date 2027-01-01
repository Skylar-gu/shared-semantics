"""Regression cases for independent six-order and donor-sign checks."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import audit_order_panel

    return audit_order_panel


def test_reorder_preserves_whole_options(audit):
    p = {"text": "Story\nS: star   T: moon   U: sun", "codes": list("STU")}
    assert audit.reordered_hash(p, (2, 0, 1)) == audit.sha(
        b"Story\nU: sun   S: star   T: moon"
    )
    with pytest.raises(ValueError):
        audit.reordered_hash(p, (1, 1, 2))
    with pytest.raises(ValueError):
        audit.reordered_hash({**p, "codes": list("TUS")}, (0, 1, 2))


def test_fixed_codebook_tie_against_a_third_choice(audit):
    # U appears first in the displayed order, but S must win a first-max tie.
    prompts = []
    records = []
    for i, visible, q in product(range(96), (False, True), audit.QUESTIONS):
        gold = "S" if q == "observer" and not visible else "T"
        p = {
            "codes": list("STU"),
            "code_to_index": {"S": 2, "T": 0, "U": 1},
            "gold": gold,
            "render_id": f"{i}-{visible}-{q}",
        }
        prompts.append(p)
        records.append(
            {
                "id": p["render_id"],
                "hash": "reordered",
                "pred": "S",
                "logits": [3.0, 0.0, 3.0],
                "margin": 0.0 if gold == "S" else -3.0,
                "correct": gold == "S",
                "top": 50,
            }
        )
    hashes = ["reordered"] * len(prompts)
    result = audit.decode(records, prompts, hashes)
    assert result["tie"].all() and (result["pred"] == 2).all()
    assert not result["correct"].any() and not result["cf"].any()
    records[0]["hash"] = "original"
    with pytest.raises(ValueError, match="permutation"):
        audit.decode(records, prompts, hashes)


def _edits(gain):
    rng = np.random.default_rng(42)
    recipient = rng.normal(size=(96, 2, 4))
    donor = rng.normal(size=(96, 2, 4))
    common = np.arange(1.0, 5.0)
    local = (donor[:, ::-1] - recipient) * gain
    shifts = {
        "common": np.tile([common, -common], (96, 1)),
        "local": local.reshape(-1, 4),
        "same": ((donor - recipient) * gain).reshape(-1, 4),
        "reverse": -local.reshape(-1, 4),
        "clean": np.zeros((192, 4)),
        "random": np.zeros((192, 4)),
    }
    norms = {k: np.linalg.norm(v, axis=-1) for k, v in shifts.items()}
    norms["random"] = norms["local"].copy()
    return common, {
        "values": {"recipient": recipient, "donor": donor},
        "norm": norms,
        "shifts": shifts,
    }


@pytest.mark.parametrize("gain", [1.0, 1.4209741353988647])
def test_one_gain_for_donor_and_controls_only(audit, gain):
    common, edits = _edits(gain)
    audit.check_edits(edits, common, gain)
    with pytest.raises(AssertionError):
        audit.check_edits(edits, common, gain + 0.1)
    edits["shifts"]["common"] *= -1
    with pytest.raises(AssertionError):
        audit.check_edits(edits, common, gain)
    edits["shifts"]["common"] *= -1
    edits["norm"]["random"][13] += 1
    with pytest.raises(AssertionError):
        audit.check_edits(edits, common, gain)
    edits["norm"]["random"][13] -= 1
    edits["shifts"]["common"] = np.tile(edits["shifts"]["common"], (6, 1))
    with pytest.raises(ValueError, match="per-order"):
        audit.check_edits(edits, common, gain)


def test_donor_pair_and_two_half_screen(audit):
    n = (96, 2, 4)
    data = {
        a: {
            "pred": np.zeros(n, int),
            "correct": np.ones(n, bool),
            "cf": np.zeros(n, bool),
            "top": np.zeros(n, int),
        }
        for a in ("clean", "same", "local", "random", "reverse")
    }
    data["local"]["cf"][:, :, 0] = True
    data["local"]["pred"][:5, :, 1] = 1
    donor_ok = np.ones(96, bool)
    donor_ok[1] = False
    tokens = np.ones((96, 2), int)
    first, miss = audit.local_gate(data, donor_ok, tokens, slice(0, 48), "en")
    second, passed = audit.local_gate(data, donor_ok, tokens, slice(48, 96), "en")
    assert first["wins"] == first["eligible"] == 94 and first["unrelated_stable"] == 86
    assert miss == ["unrelated_stable"] and not passed
    assert second["wins"] == second["eligible"] == 96
