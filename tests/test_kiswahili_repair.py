import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def repair(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import kiswahili_repair

    return kiswahili_repair


def test_repair_arms(repair):
    short = torch.randn(8, 6, 12)
    original = torch.randn_like(short)
    edits = repair.interventions(short, original, torch.Generator().manual_seed(30))
    for edit in edits.values():
        torch.testing.assert_close(edit[::2], edit[1::2])
    torch.testing.assert_close(edits["matched"][::2], original[::2])
    torch.testing.assert_close(edits["opposite"][::2], original[[2, 0, 6, 4]])
    assert not edits["identity"].any()
    torch.testing.assert_close(
        edits["random"][::2].norm(dim=-1), (original - short)[::2].norm(dim=-1)
    )


def test_repair_counting(repair):
    rows = []
    for q in repair.QUERIES:
        for v in (False, True):

            def result(correct, v=v, q=q):
                gold = int(v and q == "observer")
                return {
                    "pred": gold if correct else 1 - gold,
                    "correct": correct,
                    "outside": 0.0,
                }

            rows.append(
                {
                    "world_id": "pilot-1",
                    "query": q,
                    "visible": v,
                    "gold": result(True)["pred"],
                    "baseline": result(v),
                    "reference": result(True),
                    "identity": result(v),
                    "matched": result(not v),
                    "random": result(False),
                    "opposite": result(True),
                }
            )
    counts = repair.summarize(rows)
    assert counts["physical"]["changed_pairs"] == 0
    assert counts["physical"]["identity"]["all"]["preserved"] == 2
    assert counts["observer"]["changed_pairs"] == 1
    s = counts["observer"]["matched"]
    assert s["all"]["wrong_to_right"] == s["all"]["right_to_wrong"] == 1
    assert s["missed"]["eligible"] == s["missed"]["rescued"] == 1
    assert s["seen"]["eligible"] == s["seen"]["rescued"] == 0
    assert s["both"] == 0
    with pytest.raises(ValueError):
        repair.summarize(rows[:-1])


def test_repair_cpu_run(repair, monkeypatch, tmp_path):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = "cpu"
            self.model = SimpleNamespace(
                layers=[torch.nn.Identity() for _ in range(21)]
            )

        def forward(self, input_ids, **kwargs):
            h = input_ids.float().cumsum(1).unsqueeze(-1).expand(-1, -1, 3)
            h = self.model.layers[20](h)
            return SimpleNamespace(
                logits=h.sum(1, keepdim=True) * torch.tensor([1.0, 0.0, -1.0])
            )

    def encode(batch, tok, limit):
        for r in batch:
            ids = [
                1 if r["template"] == "short-en" else 2,
                int(r["visible"]),
                0,
                0,
                0,
                0,
                0,
                0,
            ]
            r.update(
                ids=ids,
                positions={"visibility": 1, "event_end": 6},
                tokens=8,
                code_ids=[0, 1, 2],
            )

    def decode(ids):
        return ("iona" if ids[0] else "ona") + " kitendo hicho.\n"

    tok = SimpleNamespace(pad_token_id=0, decode=decode)
    monkeypatch.setattr(repair, "encode", encode)
    monkeypatch.setattr(repair.torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(repair.pilot, "clock", lambda: 0)
    monkeypatch.setattr(repair.pilot, "profile", lambda start, tokens: tokens)
    net = Tiny()
    assert repair.run(net, tok, tmp_path)["profile"] == 384 * 6 * 8
    assert not net.model.layers[20]._forward_hooks
    assert repair.run(net, tok, tmp_path)["profile"] == 0
    record = json.loads((tmp_path / "repair" / "0000.json").read_text())[0]
    assert record["baseline"]["logits"] == record["identity"]["logits"]
    assert record["matched"]["logits"][0] - record["baseline"]["logits"][0] == 6
    assert record["opposite"]["logits"][0] - record["baseline"]["logits"][0] == 12
    summary = json.loads((tmp_path / "repair-summary.json").read_text())
    assert summary["observer"]["changed_pairs"] == 96
    assert summary["physical"]["identity"]["all"]["preserved"] == 192
