import json
from types import SimpleNamespace

import pytest
import torch

from shared_computation import reference


class Words:
    def __init__(self):
        self.vocab = {}

    def encode(self, text, **kwargs):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]

    def batch_decode(self, ids):
        words = list(self.vocab)
        return [words[i.item()] for i in ids]


def test_reference_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(reference, "N", 5)
    tokenizer = Words()
    cases = list(reference._cases(55))
    assert cases == list(reference._cases(55))
    x, spans = reference._encode(tokenizer, cases)
    assert (x[:, 0] != x[:, 1]).sum() == len(cases)
    assert (x[:, 2] != x[:, 3]).sum() == len(cases)
    assert all(c["target"] != c["donor_answer"] for c in cases)

    class Toy:
        device = "cpu"
        model = SimpleNamespace(layers=[torch.nn.Identity() for _ in range(48)])

        def __call__(self, input_ids, **kwargs):
            h = input_ids.unsqueeze(-1)
            for layer in self.model.layers:
                h = layer(h)
            visible = (h[:, spans["visibility"], 0] == tokenizer.vocab["can"]).any(1)
            liquid = input_ids[
                :, (input_ids[0] == tokenizer.vocab["pours"]).nonzero()[-1].item() + 1
            ]
            pred = torch.where(visible, liquid, tokenizer.encode("unknown")[0])
            return SimpleNamespace(logits=torch.nn.functional.one_hot(pred[:, None]))

    model = Toy()
    stats = reference.run(model, tokenizer, tmp_path, 55)
    assert stats["20_visibility"]["all_clean"] == {
        "n": 5,
        "recipient_hits": 5,
        "donor_copies": 0,
        "sham_hits": 0,
        "sham_unknown": 5,
    }
    assert stats["20_question"]["eligible"]["recipient_hits"] == 0
    assert len((tmp_path / "reference.jsonl").read_text().splitlines()) == 20
    assert json.loads((tmp_path / "reference_summary.json").read_text()) == stats
    assert all(not layer._forward_hooks for layer in model.model.layers)
    cases[0]["prompts"]["recipient"] = ("short", "incorrect", "alignment")
    with pytest.raises(ValueError):
        reference._encode(tokenizer, cases)


def test_reference_cleanup():
    layer = torch.nn.Identity()
    with pytest.raises(RuntimeError), reference._hook(layer, lambda _x: None):
        raise RuntimeError()
    assert not layer._forward_hooks
