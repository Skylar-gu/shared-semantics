from itertools import product

import numpy as np
import pandas as pd
import pytest
import torch

from experiments import regular_localize as r


def test_only_regular_prompts_with_fresh_check_cast():
    names = set(" ".join(r.NEW.values()).split())
    assert len(names) == 8
    for s, l in product(("select", "check"), r.t.LANGS):
        rows = r.panel(l, s)
        donor = r.panel(l, s + "_donor")
        assert len(rows) == len({x["text"] for x in rows}) == 576
        assert len(donor) == len({x["story"] for x in donor}) == 192
        assert [x["query"] for x in rows] == list(r.QUERIES) * 192
        old = {
            x["render_id"]: x["text"]
            for k in (s, s + "_donor")
            for x in r.t.panel(l, k)
        }
        for x in rows + donor:
            assert "," not in x["text"]
            assert (x["render_id"] in old) == (s == "select")
            if s == "select":
                assert old[x["render_id"]] == x["text"]
            else:
                assert len(names & set(x["story"].split())) == 2
        for i, x in enumerate(rows):
            opposite = rows[i + 3 if not x["visible"] else i - 3]
            assert (x["gold"] != opposite["gold"]) == (x["query"] == "observer")
            assert (x["prompt_role"] == "original_mover") == (x["query"] == "mover")
            source = donor[2 * x["idx"] + int(not x["visible"])]
            assert source["visible"] != x["visible"]
            assert not set(source["codes"]) & set(x["codes"])


def test_select_bilingual_maximin_gate_and_tie():
    row = {
        "competent": True,
        "n": 192,
        "eligible": 100,
        "wins": 80,
        "joint": 70,
        "add": 40,
        "remove": 40,
        "mover_stable": 173,
        "physical_stable": 173,
    }
    grid = {(b, l): row.copy() for b, l in product(r.BLOCKS, r.t.LANGS)}
    assert r.choose(grid) == 5
    grid[5, "en"]["joint"] = 80
    grid[5, "fr"]["joint"] = 69
    assert r.choose(grid) == 6
    grid[6, "fr"]["mover_stable"] = 172
    assert r.choose(grid) == 7
    grid[7, "fr"]["wins"] = 69
    grid[8, "fr"]["remove"] = 0
    grid[9, "fr"]["competent"] = False
    assert r.choose(grid) == 5
    grid[5, "fr"]["physical_stable"] = 172
    assert r.choose(grid) is None


@pytest.mark.parametrize("fail", ["grid", "select", "check", None])
def test_gating_order_without_validation_tuning(monkeypatch, tmp_path, fail):
    panels = {l: {s: r.panel(l, s) for s in ("select", "check")} for l in r.t.LANGS}
    panels["en"]["fit"] = []
    calls = []

    def capture(net, tok, rows, blocks):
        return {b: torch.randn(4, 4, 8) for b in blocks}, None

    def donors(net, tok, panels, axes, blocks, split, out):
        return {(l, b): l for l, b in product(r.t.LANGS, blocks)}, np.ones(
            96, dtype=bool
        )

    def forward(net, tok, rows, axis, source, arm):
        frame = pd.DataFrame(rows)
        split = rows[0]["split"]
        lang = rows[0]["language"]
        b = r.t.BLOCK
        calls.append((split, source, lang, b, arm))
        frame["margin"] = 1.0
        if arm == "swap" or (split == fail and arm == "random"):
            frame.loc[frame["query"] == "observer", "margin"] = -1.0
        if arm == "swap" and lang == "fr" and (fail == "grid" or b != 8):
            frame.loc[frame["query"] == "mover", "margin"] = -1.0
        frame["pred"] = np.where(frame.margin.gt(0), "yes", "no")
        frame["top_correct"] = frame.margin.gt(0)
        frame["outside"] = frame["norm"] = 0.0
        return frame

    monkeypatch.setattr(r, "capture", capture)
    monkeypatch.setattr(r, "check_replay", lambda *a: None)
    monkeypatch.setattr(r, "donors_for", donors)
    monkeypatch.setattr(r.t, "forward", forward)
    monkeypatch.setattr(r.t, "save_frame", lambda *a: None)
    selected, reason = r.run(None, None, panels, tmp_path, None)
    assert r.t.BLOCK == 7 and r.t.QUERIES[-1] == "original_mover"
    assert selected == (None if fail == "grid" else 8)
    assert len(pd.read_csv(tmp_path / "qualification.csv")) == len(calls)
    assert all(
        b == 8 for split, s, t, b, a in calls if a in r.CONTROLS or split == "check"
    )
    if fail:
        assert all(s == t for _, s, t, _, _ in calls)
    else:
        assert reason == "transfer evaluated"
        assert len([1 for _, s, t, _, _ in calls if s != t]) == 16
    if fail in ("grid", "select"):
        assert not any(split == "check" for split, *_ in calls)
    if fail == "grid":
        assert len(calls) == 12
