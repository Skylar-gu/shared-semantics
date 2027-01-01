from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from threadpoolctl import threadpool_limits


@pytest.fixture
def rel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import relational

    return relational


def test_relational_worlds(rel):
    splits = {}
    for split in ("fit", "dev"):
        worlds = list(rel._worlds(30, split))
        assert len(worlds) == 48
        splits[split] = {(tuple(w["agents"]), tuple(w["objects"])) for w in worlds}
        counts = Counter()
        for w in worlds:
            first, second = w["variants"]["0"]["events"]
            assert first["visible"] and not second["visible"]
            assert first["mover"] == second["mover"]
            assert first["object"] != second["object"]
            assert w["variants"]["1"]["events"] == [
                dict(first, visible=False),
                dict(second, visible=True),
            ]
            counts[first["mover"], first["object"]] += 1
        assert set(counts.values()) == {12}
    assert not splits["fit"] & splits["dev"]
    with pytest.raises(ValueError):
        list(rel._worlds(30, "test"))


def test_relational_rows(rel):
    rows = rel.panels()
    assert (
        len(rows)
        == len({r["text"] for r in rows})
        == len({r["render_id"] for r in rows})
        == 2304
    )
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        assert [r["query_seen"] for r in group] == [1, 0, 0, 1]
        assert [r["last"] for r in group] == [1, 0, 0, 2]
        assert [r["queried_event"] for r in group] == [1, 1, 2, 2]
        for r in group:
            assert r["belief"] == r["code_to_index"][r["gold"]]
            assert (r["belief"] == r["physical"]) == bool(r["query_seen"])
            assert (r["query_object"] == r["seen_object"]) == bool(r["query_seen"])
            assert (r["query_object"] == r["final_object"]) == (r["queried_event"] == 2)
        for a, b in zip(group[:2], group[2:], strict=True):
            assert a["query_object"] != b["query_object"]
            assert a["text"].splitlines()[:-2] == b["text"].splitlines()[:-2]
            assert a["text"].splitlines()[-1] == b["text"].splitlines()[-1]
    frame = pd.DataFrame(rows).assign(correct=True, top_correct=True, outside=0)
    summary = rel.behavior(frame)
    assert len(summary) == 36
    assert summary[summary.queried_event == 0].both.eq(96).all()
    assert summary[summary.queried_event != 0].both.eq(48).all()


def test_relational_decoders(rel, monkeypatch):
    monkeypatch.setattr(rel, "LAYERS", [4])
    monkeypatch.setattr(rel, "LABELS", ["query_seen", "belief", "physical"])
    frame = pd.DataFrame(rel.panels())
    frame["positions"] = [{"event_end": 8, "event1.event_end": 6, "final": 10}] * len(
        frame
    )
    # Inject a perfect final signal and spurious prefix differences between queries.
    x = torch.zeros(len(frame), 1, 2, 8)
    x[:, :, :, 0] = torch.tensor(frame.query_seen.to_numpy())[:, None, None]
    with threadpool_limits(limits=1):
        metrics = rel.evaluate(frame, x)
    assert metrics.n_fit.eq(192).all() and metrics.n_pairs.eq(96).all()
    assert metrics[metrics.method == "recency"].both_correct.eq(0).all()
    seen = metrics[(metrics.label == "query_seen") & (metrics.method == "activation")]
    assert len(seen) == 54
    assert seen[seen.site == "final"].both_correct.eq(1).all()
    assert seen[seen.site == "event_end"].accuracy.eq(0.5).all()


def test_relational_extraction_cpu(rel, monkeypatch, tmp_path):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = "cpu"
            self.config = SimpleNamespace(hidden_size=4)
            self.model = SimpleNamespace(
                layers=[torch.nn.Identity() for _ in range(45)]
            )

        def forward(self, input_ids, **kwargs):
            x = input_ids.float().unsqueeze(2).expand(-1, -1, 4)
            for layer in self.model.layers:
                x = layer(x)
            return SimpleNamespace(logits=x[:, -1:, :])

    def encode(batch, tok, limit):
        for r in batch:
            r.update(
                ids=[1, 2, 3],
                code_ids=[0, 1, 2],
                positions={"event_end": 1, "final": 2},
                tokens=3,
            )

    rows = rel.panels()[:8]
    monkeypatch.setattr(rel, "panels", lambda seed: rows)
    monkeypatch.setattr(rel, "encode", encode)
    monkeypatch.setattr(rel.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(rel.pilot, "clock", lambda: 0)
    monkeypatch.setattr(rel.pilot, "profile", lambda start, tokens: tokens)
    monkeypatch.setattr(
        rel.shutil, "disk_usage", lambda out: SimpleNamespace(free=10**11)
    )
    tok = SimpleNamespace(pad_token_id=0)
    assert rel.run(Tiny(), tok, tmp_path)["profile"] == 24
    assert rel.run(Tiny(), tok, tmp_path)["profile"] == 0
    table, x = rel.load(tmp_path, 30)
    assert len(table) == 8 and x.shape == (8, 8, 2, 4)
    assert x[:, :, 0].eq(2).all() and x[:, :, 1].eq(3).all()
    rows[0]["render_id"] = "corrupted"
    with pytest.raises(ValueError, match="Unmatched"):
        rel.load(tmp_path, 30)
