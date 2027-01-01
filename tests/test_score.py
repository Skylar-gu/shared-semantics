from types import SimpleNamespace

import torch

from shared_computation.model import inputs, positions
from shared_computation.score import score


def test_padding_and_mass():
    rows = [
        {"ids": [1, 2], "positions": {"x": 0}},
        {"ids": [1, 2, 3], "positions": {"x": 1}},
    ]
    x = inputs(rows, SimpleNamespace(pad_token_id=0), "cpu")
    assert x["attention_mask"].tolist() == [[0, 1, 1], [1, 1, 1]]
    assert x["position_ids"].tolist() == [[0, 0, 1], [0, 1, 2]]
    assert positions(rows, "x") == [-2, -2]
    r = score(
        [{"codes": list("ABC"), "code_ids": [1, 2, 3], "gold": "B"}],
        torch.tensor([[10.0, 0.0, 3.0, 1.0]]),
    )[0]
    assert r["correct"] and r["outside"] > 0.99 and r["margin"] == 2


def test_resume_manifest(tmp_path):
    import pytest

    from shared_computation.cli import check_run

    d = tmp_path / "run"
    cfg = {"seed": 42, "inputs": "abc"}
    check_run(d, cfg, False)
    with pytest.raises(ValueError):
        check_run(d, cfg, False)
    check_run(d, cfg, True)
    with pytest.raises(ValueError):
        check_run(d, {**cfg, "seed": 43}, True)


def test_reassemble_shards(tmp_path, monkeypatch):
    from shared_computation import pilot
    from shared_computation.cache import save
    from shared_computation.generate import pilot as prompts

    rows = [
        dict(r, tokens=50)
        for r in prompts(30)
        if r["query"] in ["physical", "observer"]
    ]
    ordered = sorted(
        rows, key=lambda r: (r["template"] != "explicit", r["query"] != "observer")
    )
    (tmp_path / "features").mkdir()
    (tmp_path / "scores").mkdir()
    for i in range(0, len(rows), 32):
        batch = ordered[i : i + 32]
        (tmp_path / "features" / f"{i:05}.pt").touch()
        save(
            tmp_path / "scores" / f"{i:05}.json",
            {
                "ids": [r["render_id"] for r in batch],
                "profile": {},
                "predictions": [{"correct": True, "outside": 0.0} for r in batch],
            },
        )
    for _ in range(2):
        assert pilot.behavior(None, None, rows, {"batch": 32}, tmp_path)
        import csv

        with (tmp_path / "behavior.csv").open() as f:
            ids = [r["render_id"] for r in csv.DictReader(f)]
        assert len(set(ids)) == len(ids) == len(rows)
