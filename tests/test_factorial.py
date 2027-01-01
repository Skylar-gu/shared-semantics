from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from shared_computation.clause import development_panel
from shared_computation.render import render


@pytest.fixture
def factorial(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import factorial

    return factorial


def test_replay_and_accounting(factorial):
    f = factorial
    worlds, matches, _ = development_panel(30)

    def tok(text, add_special_tokens):
        return {"input_ids": text.split()}

    chosen = f.select(worlds, tok, ["en"], 30)
    assert len(chosen) == len({w["world_id"] for w in chosen}) == 24
    assert all(w["split"] == "dev" for w in chosen)
    events = [w["variants"]["0"]["events"][0] for w in chosen]
    assert set(Counter((e["mover"], e["object"]) for e in events).values()) == {6}
    assert (
        sum(
            e["destination"] == w["initial"][1 - e["object"]]
            for w, e in zip(chosen, events, strict=True)
        )
        == 12
    )

    def task(ws):
        data = {
            (w["world_id"], v, q): render(w, "en", "explicit", q, v)
            for w in ws
            for v in (False, True)
            for q in f.QUERIES
        }
        clean = {k: {"pred": r["gold"], "correct": True} for k, r in data.items()}
        return SimpleNamespace(data=data, clean=clean, matches=matches)

    base, alt = task(worlds), task(chosen)
    rows = []
    for k in alt.data:
        r = f.label(base, alt, k)
        w, v, q = k
        # The three locations are all distinct. Seeing the move under
        # both D and V must use the altered destination, not the original.
        if q == "observer":
            start = base.data[w, False, q]["gold"]
            old = base.data[w, True, q]["gold"]
            new = alt.data[w, True, q]["gold"]
            assert len({start, old, new}) == 3
            assert r["oracle"] == {
                "zero": old if v else start,
                "destination": new if v else start,
                "visibility": start if v else old,
                "joint": start if v else new,
            }
        r["outcomes"] = {
            a: {"pred": r["oracle"].get(a, r["oracle"]["zero"])} for a in f.ARMS
        }
        rows.append(r)
    result = f.summarize(rows)
    assert result["interaction"]["observer"]["seen_only"] == 48
    assert result["interaction"]["unrelated"]["missed_flips"] == 0
    assert result["interaction"]["physical"]["missed_flips"] == 48
    assert result["interaction"]["mover"]["seen_flips"] == 48
    assert result["joint_selective"] == result["all_four_all_queries"] == 48
    assert result["destination"]["observer_0"]["preserved"] == 24
    assert result["destination"]["observer_1"]["joint_random_hits"] == 0
    assert result["joint"]["observer_0"]["eligible_hits"] == 24
    # Substituting V for V+D on missed-to-seen still flips the answer.
    rows[0]["outcomes"]["joint"]["pred"] = rows[0]["oracle"]["visibility"]
    result = f.summarize(rows)
    assert result["joint"]["observer_0"]["flips"] == 24
    assert result["joint"]["observer_0"]["hits"] == 23
    assert result["interaction"]["observer"]["seen_only"] == 47
    assert result["all_four_all_queries"] == 47
    with pytest.raises(ValueError, match="Incomplete"):
        f.summarize(rows[:-1])


def test_shift_sites_and_composition(factorial):
    f = factorial

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.device = torch.device("cpu")
            self.model = SimpleNamespace(layers={20: torch.nn.Identity()})

        def forward(self, input_ids, **kwargs):
            h = input_ids.float().cumsum(1)
            return self.model.layers[20](torch.stack([h, 2 * h], -1))

    keys = [("w", v, q) for v in (False, True) for q in f.QUERIES]

    def task(d):
        data = {}
        for k in keys:
            ids = [1, 2, d, 3, 4, 5, 6, 7]
            end = 5
            if not k[1]:
                ids.insert(4, 8)
                end += 1
            data[k] = {
                "ids": ids,
                "positions": {
                    "object": 1,
                    "destination": 2,
                    "visibility": end - 1,
                    "event_end": end,
                    "query.item": end + 2,
                },
                "code_to_index": {"A": 0},
            }
        return SimpleNamespace(
            data=data,
            sites=["a", "b"],
            keys=keys,
            net=Tiny(),
            tok=SimpleNamespace(pad_token_id=0),
            delta=lambda k: torch.ones(len(k), 2, 2),
        )

    base, alt = task(5), task(8)
    widths = f.prepare_sites(base, alt)
    assert widths == {("w", False): 5, ("w", True): 4}
    dx = f.shifts(base, alt, keys, widths, torch.eye(2), 0.7, 30)
    assert set(dx) == set(f.ARMS)
    for x in dx.values():
        assert torch.equal(x, x[::4].repeat_interleave(4, dim=0))
    assert not dx["zero"].any()
    assert not dx["destination"][4:, 0].any()
    assert torch.equal(dx["destination"][0], torch.tensor([[3.0, 6.0]] * 5))
    assert torch.equal(dx["visibility"][0, -2:], 0.7 * torch.eye(2))
    torch.testing.assert_close(dx["joint"], dx["visibility"] + dx["destination"])
    torch.testing.assert_close(dx["joint"].norm(dim=-1), dx["random"].norm(dim=-1))
    assert not base.net.model.layers[20]._forward_hooks
    alt.data[keys[0]]["ids"][-1] = 17
    with pytest.raises(ValueError, match="Misaligned"):
        f._span(base.data[keys[0]], alt.data[keys[0]])
