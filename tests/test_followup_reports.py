import importlib.util
from itertools import product
from pathlib import Path

import pandas as pd
import pytest


def module(name):
    path = Path(__file__).parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_paired_cue_effect():
    paired = module("cue_effects").paired
    frame = pd.DataFrame(
        [
            {
                "base_world_id": i,
                "other_visible": other,
                "visible": v,
                "named": named,
                "hint": hint,
                "correct": v or named or hint,
            }
            for i, other, v, named, hint in product(
                range(48), [False, True], [False, True], [False, True], [False, True]
            )
        ]
    )
    x = paired(frame)
    assert x["interaction"]["difference"] == -1
    assert x["hint"]["unseen"] == {"repaired": 96, "regressed": 0}
    assert x["both"]["ci95"] == [1.0, 1.0]
    with pytest.raises(ValueError):
        paired(frame.iloc[1:])


def test_other_visibility_cannot_change_gold():
    interference = module("cue_effects").interference
    g = pd.DataFrame(
        [
            {
                "base_world_id": i,
                "language": lang,
                "visible": False,
                "event_index": t,
                "other_visible": other,
                "named": False,
                "hint": False,
                "gold": 0,
                "correct": not other,
            }
            for i, lang, t, other in product(
                range(48), ["en", "fr", "zh"], [1, 2], [True, False]
            )
        ]
    )
    x = interference(g)
    assert x["ci95"] == [1.0, 1.0] and x["right_to_wrong"] == 288
    g.loc[0, "gold"] = 1
    with pytest.raises(ValueError):
        interference(g)
