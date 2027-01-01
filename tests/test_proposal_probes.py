from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits


@pytest.fixture
def probes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import proposal_probes

    return proposal_probes


@pytest.fixture
def panel():
    rows = []
    for split, start in (("fit", 0), ("dev", 4)):
        formats = (
            [("en", "explicit")]
            if split == "fit"
            else list(product(("en", "fr", "zh"), ("explicit", "paraphrase")))
        )
        for i, (pair, m, p, o) in enumerate(
            product(
                combinations(range(start, start + 4), 2), range(2), range(2), range(4)
            )
        ):
            for (lang, form), v in product(formats, (True, False)):
                rows.append(
                    {
                        "world_id": f"{split}-{i}",
                        "render_id": f"render-{len(rows)}",
                        "split": split,
                        "language": lang,
                        "template": form,
                        "agents": list(pair),
                        "mover": m,
                        "physical": p,
                        "visible": v,
                        "object": o,
                        "observer": p if v else 1 - p,
                        "text": f"{split} {lang} {form} {i} {'seen' if v else 'missed'}.",
                        "tokens": 31 + v,
                    }
                )
    return pd.DataFrame(rows)


def test_proposal_frozen_fit_and_output(panel, probes, tmp_path, monkeypatch):
    folder = tmp_path / "activations"
    folder.mkdir()
    x = torch.zeros((len(panel), 2, 12), dtype=torch.bfloat16)
    for i, r in enumerate(panel.itertuples()):
        # The French features reverse the observer coordinate. Refitting
        # on development would incorrectly lift French accuracy above zero.
        value = r.observer if r.language != "fr" else 1 - r.observer
        x[
            i,
            1,
            [value, 2 + r.physical, 4 + int(r.visible), 6 + r.object, 10 + r.mover],
        ] = 1
    # Deliberately separate each visibility pair into two different shards.
    for i in range(2):
        torch.save(
            {
                "records": panel.iloc[i::2].to_dict("records"),
                "features": x[i::2],
                "layers": [0, 1],
            },
            folder / f"{i}.pt",
        )
    monkeypatch.setattr("sys.argv", ["proposal_probes.py", str(tmp_path)])
    probes.main()
    df = pd.read_parquet(tmp_path / "probe_metrics.parquet")
    assert len(df) == 6 * (5 * (4 + 2 * 3) + 1)
    assert df.n_worlds.eq(96).all() and df.n_fit.eq(192).all()
    assert df[df.label.isin(["observer", "visible"])].n_changed.eq(96).all()
    assert df[~df.label.isin(["observer", "visible"])].n_changed.eq(0).all()
    second = df[(df.layer == 1) & (df.method == "activation")]
    reversed_ = (second.label == "observer") & (second.target == "fr")
    assert (
        second[reversed_].both_correct.eq(0).all()
        and second[reversed_].accuracy.eq(0).all()
    )
    assert second[~reversed_].n_both_correct.eq(96).all()
    assert (
        df[(df.method == "length") & (df.label == "visible")]
        .balanced_accuracy.eq(1)
        .all()
    )
    assert df[df.method == "recency"].both_correct.eq(0).all()
    # Check the precise shuffled fit independently with a primal ridge solve.
    ordered = panel[panel.split == "fit"].sort_values(["world_id", "visible"])
    raw = x[:, 1].double().numpy()
    z = raw - raw[ordered.index].mean(0)
    z /= np.sqrt(np.mean(np.sum(z[ordered.index] ** 2, axis=1)))
    fit = z[ordered.index]
    signed = ordered.observer.to_numpy() * 2 - 1
    weights = np.linalg.solve(
        fit.T @ fit + 0.1 * np.eye(12),
        fit.T @ np.random.default_rng(30).permutation(signed),
    )
    expected = (z @ weights > 0) == panel.observer.to_numpy()
    shuffled = df[
        (df.method == "shuffled") & (df.label == "observer") & (df.layer == 1)
    ]
    for row in shuffled.itertuples():
        mask = (
            (panel.language == row.target)
            & (panel.split == "dev")
            & (panel.template == row.template)
        )
        assert row.accuracy == expected[mask].mean()
    summary = pd.read_csv(tmp_path / "probe_table.csv")
    assert len(summary) == len(df) // 3 and "zh_both_correct" in summary
    with pytest.raises(FileExistsError):
        probes.main()
    # Corrupted shard geometry cannot silently reorder layers.
    torch.save({"records": [{}], "features": x[:1], "layers": [1, 2]}, folder / "2.pt")
    with pytest.raises(ValueError, match="layout"):
        probes.load(tmp_path)


def test_primary_only_and_bad_metadata(panel, probes):
    data = panel[panel.template == "explicit"].copy()
    probes.validate(data)
    with pytest.raises(ValueError, match="visibility pairs"):
        probes.validate(data.iloc[1:])
    for index, key, value, message in [
        (192, "world_id", "fit-0", "overlap"),
        (192, "text", data.at[0, "text"], "overlap"),
        (192, "observer", 1 - data.at[192, "observer"], "Belief"),
        (0, "template", "paraphrase", "explicit English"),
        (0, "split", "test", "split"),
        (0, "render_id", data.at[1, "render_id"], "duplicate"),
    ]:
        invalid = data.copy()
        invalid.at[index, key] = value
        with pytest.raises(ValueError, match=message):
            probes.validate(invalid)
    invalid = data.copy()
    invalid["agents"] = invalid.agents.map(lambda pair: [a % 4 for a in pair])
    with pytest.raises(ValueError, match="leakage"):
        probes.validate(invalid)


def test_deterministic_pairing(panel, probes):
    df = panel[panel.template == "explicit"].copy()
    x = torch.zeros(len(df), 1, 3, dtype=torch.bfloat16)
    x[:, 0, 0] = torch.tensor(df.visible.to_numpy())
    with threadpool_limits(limits=1):
        a = probes.evaluate(df, x, [0])
        b = probes.evaluate(df.iloc[::-1], x.flip(0), [0])
    pd.testing.assert_frame_equal(a, b)
