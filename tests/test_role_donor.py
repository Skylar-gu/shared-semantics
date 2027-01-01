"""Audit donor assignment without GPU models or historical output dependencies."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import role_donor

    return role_donor


def test_canonical_assignment_and_selectivity(study):
    donor = study.panel("donor")
    dev = study.panel("dev")
    study.assign(dev, donor)
    index = {r["story_id"]: r for r in donor}
    for r in dev:
        before = index[r["same"]]
        after = index[r["swap"]]

        def first_sees(t):
            a = next(x for x in t["opening"] if x != t["roles"][2])
            return t["access"][t["roles"].index(a)]

        assert first_sees(before) == first_sees(r) != first_sees(after)
        for t in (before, after):
            assert t["positive_first"] == r["positive_first"]
            assert set(t["codes"]).isdisjoint(r["codes"])
    for batch in study.batched(dev, 4):
        assert len({(r["story"], r["swap"], r["same"]) for r in batch}) == 1
    donor = pd.DataFrame(donor).assign(margin=1.0)
    clean = pd.DataFrame(dev).assign(margin=1.0, norm=0.0)
    clean["pred"] = clean.gold
    swap = clean.copy()
    swap.loc[swap["query"].isin(["A", "B"]), "margin"] = -1.0
    swap["pred"] = clean.set_index("render_id").loc[clean.cf_render_id].gold.to_list()
    arms = {arm: swap if arm in ("swap", "self_full") else clean for arm in study.ARMS}
    table, stats = study.metrics(donor, arms)
    assert stats["screen"] and stats["joint_over_random"] == [1.0, 1.0]
    row = table[table.arm == "swap"].iloc[0]
    assert row.eligible == row.joint == row.both == 384
    assert row.A_clean_pairs == 192 and row.B_clean_pairs == 192
    donor.loc[0, "margin"] = 0.0
    swap.loc[0, "margin"] = 0.0
    swap.loc[10, "pred"] = "invalid"
    table, stats = study.metrics(donor, arms)
    row = table[table.arm == "swap"].iloc[0]
    assert row.eligible == 382 and row.all_both == 383 and row.all_joint == 382
    assert row.physical_stable == 383
    with pytest.raises(ValueError):
        study.metrics(donor, {**arms, "clean": clean.iloc[1:]})


def test_dose_and_orthogonality(study):
    x = torch.randn(384, 10, 12)
    axis, orth = study.basis(x)
    z = torch.randn(384, 10)
    swapped = study.edit(x, z, axis, orth, "swap")
    sham = study.edit(x, z, axis, orth, "random")
    torch.testing.assert_close(study.project(swapped, axis), z)
    torch.testing.assert_close(study.project(sham, axis), study.project(x, axis))
    torch.testing.assert_close((swapped - x).norm(dim=-1), (sham - x).norm(dim=-1))
    with pytest.raises(ValueError):
        study.basis(x[:100])


def test_hook_and_question_routing(study):
    if not (study.apertus.DEST / "tokenizer.json").exists():
        pytest.skip("Apertus tokenizer absent")
    tok = study.apertus.tokenizer()
    panels, prefixes = study.prepare(tok)
    rows = panels["dev"][:32]
    layer = torch.nn.Identity()

    class Toy:
        device = torch.device("cpu")
        model = SimpleNamespace(layers=[None] * 7 + [layer])

        def __call__(self, input_ids, **kwargs):
            h = (
                input_ids.unsqueeze(-1)
                .expand(-1, -1, 8)
                .remainder(10)
                .to(torch.bfloat16)
            )
            x = layer(h)
            return SimpleNamespace(
                logits=x.float().mean((1, 2))[:, None, None].expand(-1, 1, len(tok))
            )

    axis, orth = study.basis(torch.randn(384, 10, 8))
    donors = {p["story_id"]: torch.randn(10) for p in prefixes["donor"]}
    alts = {p["story_id"]: torch.randn(10, 8) for p in prefixes["dev"]}
    for arm in study.ARMS:
        frame = study.forward(Toy(), tok, rows, axis, orth, donors, alts, arm)
        assert len(frame) == 32
        assert (
            frame.groupby("story_id")
            .requested.apply(lambda s: len(set(map(tuple, s))))
            .eq(1)
            .all()
        )
        assert not layer._forward_hooks


def test_literal_story_replay_rejects_bad_gold(study):
    from scripts.audit_role_donor import parse

    for r in study.panel("dev"):
        parse(r)
    with pytest.raises(AssertionError):
        parse({**r, "gold": next(c for c in r["codes"] if c != r["gold"])})
