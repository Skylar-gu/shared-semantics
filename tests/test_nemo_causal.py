import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from threadpoolctl import threadpool_limits


@pytest.fixture
def nemo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import nemo_causal

    return nemo_causal


def test_nemo_panels(nemo):
    records = nemo.panels()
    ids = set()
    for name, n in (("localize", 32), ("train", 64), ("dev", 56), ("fresh", 56)):
        worlds, matches, rows = records[name]
        lookup = {w["world_id"]: w for w in worlds}
        assert len(worlds) == len(matches) == n
        assert len({r["render_id"] for r in rows}) == len(rows) == 8 * n
        assert not ids.intersection(lookup)
        ids.update(lookup)
        for w in worlds:
            assert w["split"] == ("fit" if name in ("localize", "train") else "dev")
            donor = lookup[matches[w["world_id"]]]
            assert matches[donor["world_id"]] == w["world_id"]
            for key in ("agents", "objects", "locations", "codes"):
                assert not set(w[key]).intersection(donor[key])
        assert all(r["language"] == "en" and r["template"] == "explicit" for r in rows)


def test_nemo_selection(nemo):
    trials = {
        layer: {"eligible": 60, "hits": 52, "joint": 45} for layer in nemo.LAYER_GRID
    }
    assert nemo.select(trials) == 8
    trials[16]["hits"] = 55
    assert nemo.select(trials) == 16
    trials[32].update(joint=46, hits=49)
    assert nemo.select(trials) == 32
    trials[24]["eligible"] = 48
    with pytest.raises(ValueError):
        nemo.select(trials)


def test_joint_requires_eligible_and_unchanged(nemo):
    rows = [
        {
            "world_id": "w",
            "visible": True,
            "query": q,
            "pred": "B" if q == "observer" else "A",
            "gold": "A",
            "cf_gold": "B" if q == "observer" else "A",
            "clean": "A",
            "donor_ok": True,
        }
        for q in nemo.QUERIES
    ]
    assert nemo.joint(rows) == 1
    rows[0]["donor_ok"] = False
    assert nemo.joint(rows) == 0
    rows[0]["donor_ok"] = True
    rows[-1]["pred"] = "C"
    assert nemo.joint(rows) == 0


def test_nemo_mock_pipeline(nemo, monkeypatch, tmp_path):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = "cpu"
            self.model = SimpleNamespace(
                layers=[torch.nn.Identity() for _ in range(40)]
            )
            self.register_buffer(
                "weight",
                torch.randn(6, 18, generator=torch.Generator().manual_seed(7)) * 0.1,
            )

        def forward(self, input_ids, **kwargs):
            h = torch.nn.functional.one_hot(input_ids, num_classes=6).float()
            for layer in self.model.layers:
                h = layer(h)
            return SimpleNamespace(logits=h.sum(1, keepdim=True) @ self.weight)

    def fake_prepare(rows, tok):
        sites = [f"clause_{i}" for i in range(4)]
        for r in rows:
            n = int(r["world_id"].split("-")[-1])
            flag = int(r["visible"])
            r.update(
                tokens=5,
                ids=[(n + flag) % 6, (n // 2 + flag) % 6, flag, 2 * flag, 3],
                code_ids=[ord(c) - 65 for c in r["codes"]],
                positions=dict(zip(sites, range(4), strict=True)),
            )
        return sites

    monkeypatch.setattr(nemo, "prepare", fake_prepare)
    monkeypatch.setattr(nemo.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(nemo.pilot, "clock", lambda: 0)
    monkeypatch.setattr(nemo.pilot, "profile", lambda start, tokens: tokens)
    tok = SimpleNamespace(pad_token_id=0)
    net = Tiny()
    with threadpool_limits(limits=1):
        first = nemo.run(net, tok, nemo.panels(), tmp_path, {"results": {}})
        resumed = nemo.run(net, tok, nemo.panels(), tmp_path, {"results": {}})
    selected = first["results"]["localize"]["selected"]
    assert selected in nemo.LAYER_GRID
    state = torch.load(
        tmp_path / "train" / "basis.pt", weights_only=True, map_location="cpu"
    )
    assert state["layer"] == selected and len(state["trace"]) == 32
    assert state["trained"].shape == (4, 6)
    assert all(t["gradient"] > 0 for t in state["trace"])
    for name in ("dev", "fresh"):
        a = first["results"][name]
        b = resumed["results"][name]
        assert a["layer"] == selected and a["trials"] == b["trials"]
        assert a["trials"]["identity"]["preserved"] == dict.fromkeys(
            nemo.QUERIES[1:], 112
        )
        assert not a["passed"] and not first["passed"]
        assert not a["clean"]["passed"]
        assert b["profile"] == 448 * 5
        assert a["profile"] == 448 * 5 * 6
        assert len(json.loads((tmp_path / name / "clean.json").read_text())) == 448
    assert not any(layer._forward_hooks for layer in net.model.layers)
