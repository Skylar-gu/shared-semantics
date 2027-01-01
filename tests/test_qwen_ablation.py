"""Foreign fit and disruption controls on synthetic activations and Qwen prompts."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from shared_computation import ablation as ab


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import qwen_ablation

    return qwen_ablation


def sample(lang):
    x = torch.zeros(64, 2, 5 if lang == "fr" else 4, 8)
    x[:, 1, :, 0] = 4.0
    x[:, :, :, 1] = 10.0
    return x


def test_foreign_only_and_signed_center():
    x, y = sample("en"), sample("zh")
    s = ab.fit_foreign("fr", {"en": x, "zh": y}, 30)
    assert s["axis"][:, 0].eq(1).all()
    assert s["center"].eq(2).all()
    with pytest.raises(ValueError):
        ab.fit_foreign("fr", {"en": x, "zh": y, "fr": sample("fr")}, 30)
    with pytest.raises(ValueError):
        ab.fit_foreign("fr", {"en": x, "zh": y[:63]}, 30)
    with pytest.raises(ValueError):
        ab.fit_foreign("fr", {"en": x, "zh": y.flip(1)}, 30)


@pytest.mark.parametrize("lang", ab.LANGS)
@pytest.mark.parametrize("arm", ["erase", "shuffle"])
def test_disruption_isometry_and_recovery(lang, arm):
    state = ab.fit_foreign(lang, {l: sample(l) for l in ab.LANGS if l != lang}, 30)
    x = torch.randn(24, 5 if lang == "fr" else 4, 8)
    index = ab.permutation(24, 6, False)
    y, z, want, _, after, dose = ab.intervene(x, lang, state, arm, index)
    sham, *_ = ab.intervene(x, lang, state, arm + "_random", index)
    restored, *_ = ab.intervene(x, lang, state, arm + "_restore", index)
    torch.testing.assert_close(after, want)
    torch.testing.assert_close(
        want, state["center"].expand_as(z) if arm == "erase" else z[index]
    )
    torch.testing.assert_close((y - x).norm(dim=-1), (sham - x).norm(dim=-1))
    torch.testing.assert_close((y - x).flatten(1).norm(dim=1), dose.norm(dim=1))
    torch.testing.assert_close(ab.project(lang, sham, state["axis"]), z)
    torch.testing.assert_close(restored, x)
    if lang == "fr":
        torch.testing.assert_close(x[:, 2] - x[:, 3], y[:, 2] - y[:, 3])


@pytest.mark.parametrize("reverse", [False, True])
def test_shuffle_breaks_correlation_and_preserves_marginals(reverse):
    index = ab.permutation(24, 6, reverse)
    rows = torch.arange(24)
    assert torch.equal(index.sort().values, rows)
    assert (index % 6 == rows % 6).all()
    assert (index // 12 != rows // 12).all()
    assert ((index // 6 % 2) == (rows // 6 % 2)).sum() == 12


@pytest.mark.skipif(not os.getenv("QWEN_PATH"), reason="Local Qwen tokenizer required")
def test_no_system_and_batched_forward_hook(runner):
    tok = runner.model.tokenizer({})
    fits, dev, sites = runner.prepare(tok)
    assert all(len(x) == 128 for x in fits.values())
    assert all(len(x) == 672 for x in dev.values())
    for lang in ab.LANGS:
        for r in dev[lang] + fits[lang]:
            assert (
                tok.decode(r["ids"])
                == "<|im_start|>user\n"
                + r["text"]
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
    layer = torch.nn.Identity()

    class Toy:
        model = SimpleNamespace(layers=[None] * 20 + [layer])
        device = torch.device("cpu")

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

    rows = dev["fr"][:24]
    s = ab.fit_foreign("fr", {l: sample(l) for l in ("en", "zh")}, 30)
    data = [
        r
        for arm in ab.ARMS
        for r in runner.trial(Toy(), tok, rows, sites["fr"], s, arm)
    ]
    runner.verify_batch(rows, data)
    with pytest.raises(ValueError):
        runner.verify_batch(rows, data[:-1])
    assert not layer._forward_hooks


def test_recount_strict_ties_and_linked_uncertainty(runner):
    import numpy as np

    from experiments import qwen_ablation_report as report

    row = SimpleNamespace(
        gold="A", pred="A", codes=list("ABC"), logits=[1, 1, 0], margin=0.0
    )
    assert not report.strict(row)
    row.margin = 1
    with pytest.raises(ValueError):
        report.strict(row)
    clusters = np.repeat(np.arange(28), 4)
    included = np.ones(112, dtype=bool)
    point, lo, hi, draws = report.paired_rate(
        np.tile([1, -1, 1, -1], 28), included, clusters
    )
    assert (point, lo, hi, draws) == (0.0, 0.0, 0.0, 5000)
    with pytest.raises(ValueError):
        report.paired_rate(np.ones(112), included, np.arange(112))
    point, lo, hi, draws = report.paired_rate(np.ones(112), ~included, clusters)
    assert np.isnan(point) and draws == 0


def test_recount_full_artifacts_and_denominators(runner, tmp_path):
    import pandas as pd

    from experiments import qwen_ablation_report as report

    rows = runner.dev_rows()
    panels = {"fits": {}, "dev": rows}
    manifest = {
        "dev": report.digest(rows),
        "fits": report.digest({}),
        "sources": {l: [s for s in ab.LANGS if s != l] for l in ab.LANGS},
    }
    table = []
    axes = {}
    for lang in ab.LANGS:
        state = ab.fit_foreign(lang, {l: sample(l) for l in ab.LANGS if l != lang}, 30)
        state["center"].fill_(2.0)  # fixed neutral coordinate for this fixture
        axes[lang] = state
        for offset in range(0, 672, 24):
            batch = rows[lang][offset : offset + 24]
            donor = ab.permutation(24, 6, bool(batch[0]["cluster"] % 2))
            for i, r in enumerate(batch):
                r["code_ids"] = [1, 2, 3]
                for arm in ab.ARMS:
                    want_erase = arm.startswith("erase")
                    z = 4 * int(r["visible"])
                    goal = (
                        2
                        if want_erase
                        else (
                            4 * int(batch[donor[i].item()]["visible"])
                            if arm.startswith("shuffle")
                            else z
                        )
                    )
                    success = not (
                        arm == "erase" and r["query"] == "observer" and r["visible"]
                    )
                    logits = [0.0, 0.0, 0.0]
                    logits[r["codes"].index(r["gold"])] = 1.0 if success else -1.0
                    table.append(
                        {
                            **r,
                            "arm": arm,
                            "logits": logits,
                            "margin": 1.0 if success else -1.0,
                            "pred": r["codes"][logits.index(max(logits))],
                            "shuffle_from": batch[donor[i].item()]["render_id"]
                            if arm.startswith("shuffle")
                            else None,
                            "before": [float(z)] * 4,
                            "requested": [float(goal)] * 4,
                            "dose": [float(abs(goal - z))] * 4,
                            "applied_norm": [float(abs(goal - z))] * 4,
                            "outside": 0.0,
                            "disrupted": [
                                float(
                                    goal
                                    if arm
                                    in (
                                        "erase",
                                        "shuffle",
                                        "erase_restore",
                                        "shuffle_restore",
                                    )
                                    else z
                                )
                            ]
                            * 4,
                            "after": [float(goal if arm in ("erase", "shuffle") else z)]
                            * 4,
                        }
                    )
    manifest["dev"] = report.digest(rows)
    runner.cache.save(tmp_path / "panels.json", panels)
    runner.cache.save(tmp_path / "manifest.json", manifest)
    runner.cache.save(
        tmp_path / "status.json",
        {
            "manifest": report.digest(manifest),
            "complete": True,
            "trial_count": len(table),
        },
    )
    torch.save(axes, tmp_path / "axes.pt")
    pd.DataFrame(table).to_parquet(tmp_path / "interventions.parquet", index=False)
    data = report.audit(tmp_path)
    counts, effects, screens = report.summarize(data)
    assert report.shuffle_conditions(data).n.eq(56).all()
    assert screens[screens.arm == "erase"].screen.all()
    assert not screens[screens.arm == "shuffle"].screen.any()
    obs = counts[(counts.arm == "erase") & (counts["query"] == "observer")]
    assert (
        obs.eligible.eq(112).all()
        and obs.lost.eq(56).all()
        and obs.changed_pairs.eq(56).all()
    )
    assert counts[counts["query"] == "physical"].changed_pairs.eq(0).all()
    assert effects.valid_draws.eq(5000).all()
    with pytest.raises(ValueError):
        report.summarize(data.iloc[1:])
