import numpy as np
import pandas as pd
import pytest
import torch

from experiments import apertus_transfer as t


def test_disjoint_panels_and_translated_donors():
    names = [name for s in t.CASTS.values() for name in s.split()]
    assert len(set(names)) == len(names)
    for split in ("select", "check"):
        for lang in t.LANGS:
            rows = list(t.panel(lang, split))
            donors = list(t.panel(lang, split + "_donor"))
            assert len({r["render_id"] for r in rows}) == 96 * 2 * 4
            assert len({s["story"] for s in donors}) == 192
            assert sorted(r["idx"] for r in rows[::8]) == list(range(96))
            for i, r in enumerate(rows):
                j = 2 * r["idx"] + int(not r["visible"])
                assert donors[j]["visible"] != r["visible"]
                assert not set(donors[j]["codes"]) & set(r["codes"])
                assert r["text"].startswith(r["story"])
                assert (rows[i ^ 4]["gold"] != r["gold"]) == (r["query"] == "observer")
            latent = [
                (r["idx"], r["physical"], r["visible"], r["query"])
                for r in rows + donors
            ]
            if lang == "en":
                ref = latent
            else:
                assert ref == latent


def test_projection_and_rotated_offset():
    g = torch.Generator().manual_seed(1)
    h = torch.randn(20, 4, 50, generator=g).bfloat16()
    a = torch.nn.functional.normalize(torch.randn(4, 50, generator=g), dim=1)
    d = torch.randn(20, 4, generator=g)
    result = t.apply_edit(h, a, d, "swap")
    assert result.dtype == h.dtype
    torch.testing.assert_close(t.project(result, a), d, atol=0.01, rtol=0.01)
    sham = t.apply_edit(h, a, d, "random")
    torch.testing.assert_close(
        t.project(sham, a), t.project(h, a), atol=0.01, rtol=0.01
    )
    x = torch.randn(64, 4, generator=g)
    q = torch.linalg.qr(torch.randn(4, 4, generator=g)).Q
    torch.testing.assert_close(t.rotate(x, x @ q + 6, d), d @ q + 6)


def test_ties_mask_and_cluster_intervals():
    base = pd.DataFrame(t.panel("en", "check"))
    base["pred"] = base.gold
    base["margin"] = 1.0
    base["top_correct"] = True
    base["outside"] = base["norm"] = 0.0
    base.loc[0, "margin"] = 0.0
    trial = base.copy()
    trial.loc[trial["query"] == "observer", "margin"] = -1.0
    trial.loc[4, "margin"] = 0.0
    valid = np.ones(96, dtype=bool)
    valid[base.iloc[8].idx] = False
    row, x = t.assess(base, trial, valid)
    assert (row["eligible"], row["paired"], row["wins"], row["ties"]) == (
        189,
        95,
        188,
        1,
    )
    assert row["add_n"] == 94 and row["remove_n"] == 95
    assert row["mover_stable"] == 192 and row["joint"] == 188
    assert t.intervals({"swap": x}, x)["gap_upper"] == 0
    with pytest.raises(ValueError):
        t.intervals({"swap": x}, np.zeros_like(x))
    with pytest.raises(ValueError):
        t.assess(base, trial.iloc[::-1], valid)


def test_gate_rejects_mover_damage_and_sham_success():
    row = {
        "competent": True,
        "add": 40,
        "remove": 40,
        "wins": 80,
        "eligible": 100,
        "n": 192,
        "mover_stable": 173,
        "physical_stable": 192,
        "sham_lower": 0.1,
    }
    rows = {
        "swap": row,
        "same": {"observer_stable": 173},
        "random": {"wins": 50},
        "reverse": {"wins": 0},
    }
    assert t.passes(rows)
    row["mover_stable"] = 172
    assert not t.passes(rows)
    row["mover_stable"] = 173
    rows["random"]["wins"] = 51
    assert not t.passes(rows)
