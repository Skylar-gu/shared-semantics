from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import recipient_binding

    return recipient_binding


def test_shuffle_matches_roles_and_keeps_layout_together(study):
    schedule = study.schedule(100)
    assert np.array_equal(np.sort(schedule), np.tile(np.arange(48), (100, 1)))
    assert np.all(schedule // 6 == np.arange(48) // 6)
    repeated = np.zeros((48, 32), int)
    repeated[:, ::2] = 12
    s = study.agreement(repeated, repeated, schedule)
    assert s["p"] == 1 and s["both"] == s["null_mean"] == 768
    specific = np.zeros_like(repeated)
    specific[np.arange(48), np.arange(48) % 6] = 12
    t = study.agreement(specific, specific * 2, schedule)
    assert t["both"] == 48 and t["exact"] == 0 and t["p"] == 1 / 101
    np.testing.assert_allclose(study.holm([0.03, 0.01, 0.025]), [0.05, 0.03, 0.05])


def test_transitions_match_box_roles_even_when_letters_differ(study):
    x = pd.DataFrame(
        {
            "clean": list("ABCXYZ"),
            "fr": list("BCAYZX"),
            "control_gold": list("AAAXXX"),
            "origin": list("BBBYYY"),
        }
    )
    np.testing.assert_array_equal(study.transitions(x, "fr"), [12, 23, 31, 12, 23, 31])
    np.testing.assert_array_equal(study.transitions(x, "clean"), np.zeros(6))


def test_unpaired_layout_is_rejected(study):
    panel = pd.read_csv("reports/evidence/jan01/binding/cases.csv")
    trio = {k: panel.copy() for k in study.LANGS}
    trio["en"] = panel.sample(frac=1, random_state=0)
    assert study.compare(trio).iloc[0].jaccard == pytest.approx(
        ((panel.en_change & panel.fr_change).sum())
        / ((panel.en_change | panel.fr_change).sum())
    )
    trio["zh"].loc[0, "origin"] = "bad"
    with pytest.raises(ValueError, match="origin"):
        study.compare(trio)
