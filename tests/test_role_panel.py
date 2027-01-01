"""Role-panel tests use the CPU and never load model weights."""

from collections import Counter
from itertools import product
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def panel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import role_panel

    return role_panel


def test_fresh_splits_and_counterbalancing(panel):
    from experiments import part2_stories, proposal
    from shared_computation import render

    ids, cast = set(), set()
    for lang, names in panel.NAMES.items():
        assert len(set(names.split())) == 8
        for older in (proposal, part2_stories, render):
            assert set(names.split()).isdisjoint(older.NAMES[lang].split())
    for split in panel.SPLITS:
        worlds = list(panel.worlds(split))
        keys = {w["world_id"] for w in worlds}
        people = {i for w in worlds for i in w["roles"]}
        assert len(keys) == len(worlds) == 96
        assert len(people) == 4
        assert ids.isdisjoint(keys) and cast.isdisjoint(people)
        ids.update(keys)
        cast.update(people)
        assert Counter((w["object"], w["destination"]) for w in worlds) == {
            k: 12 for k in product(range(4), range(2))
        }
        for j in range(3):
            assert Counter(w["roles"][j] for w in worlds) == dict.fromkeys(people, 24)
            assert Counter(w["opening"].index(w["roles"][j]) for w in worlds) == {
                0: 32,
                1: 32,
                2: 32,
            }
        assert (
            sum(
                w["opening"].index(w["roles"][0]) < w["opening"].index(w["roles"][1])
                for w in worlds
            )
            == 48
        )
    with pytest.raises(ValueError):
        list(panel.worlds("test"))


def test_story_replay_and_contrasts(panel):
    # Compare complete texts so word inventory, question and move are covered.
    for w, lang in product(panel.worlds("dev"), panel.NAMES):
        cast = [panel.NAMES[lang].split()[i] for i in w["roles"]]
        cells = {}
        for order, access in product(panel.ORDERS, panel.ACCESS):
            rows = list(panel.render(w, lang, order, access))
            assert len(rows) == 6
            cells[order, access] = rows
            for r in rows:
                q = r["query"]
                story = r["story"]
                assert all(story.count(name) == 2 for name in cast)
                assert [story.rindex(cast["AB".index(k)]) for k in order] == sorted(
                    story.rindex(name) for name in cast[:2]
                )
                if q != "physical":
                    person = cast[("A", "B", "mover").index(q)]
                    assert person in r["text"][len(story) :]
                elif lang == "zh":
                    assert r["text"].endswith("颜色是")
                knows = q in ("mover", "physical") or access["AB".index(q)] == "1"
                assert (
                    r["gold"]
                    == r["codes"][w["destination"] if knows else 1 - w["destination"]]
                )
        for task, q, order, a, other, b in panel.contrasts():
            assert a["AB".index(q)] == "0" and b["AB".index(q)] == "1"
            changed = {"A", "B"} if task == "swap" else {q}
            for r, s in zip(cells[order, a], cells[other, b], strict=True):
                assert (r["gold"] != s["gold"]) == (r["query"] in changed)
                if task == "swap":
                    assert order != other and a == b[::-1]
                    assert Counter(r["text"]) == Counter(s["text"])
                    # Swapping names only in the two access clauses recovers s.
                    left, right = r["story"], s["story"]
                    boundary = min(left.rindex(n) for n in cast[:2])
                    x, y = cast[:2]
                    assert (
                        left[:boundary]
                        + left[boundary:].replace(x, "#").replace(y, x).replace("#", y)
                        == right
                    )
                else:
                    assert order == other
                    assert sum(x != y for x, y in zip(a, b, strict=True)) == 1


def test_summary_strict_gates_and_unchanged_roles(panel):
    frame = pd.DataFrame(panel.prompts("dev"))
    perfect = frame.assign(
        margin=1.0,
        correct=True,
        pred=frame.gold,
        outside=0.1,
        top_correct=True,
        top_in_colors=True,
    )
    # Force ties on one role and one wording in a single language.
    ties = (
        (frame.language == "en") & (frame["query"] == "A") & (frame.wording == "belief")
    )
    perfect.loc[ties, "margin"] = 0
    perfect.loc[
        (frame.language == "zh") & (frame["query"] == "physical"), "outside"
    ] = 0.8
    results = panel.summarize(perfect.sample(frac=1, random_state=28))
    gates = results["qualification"]
    assert len(gates) == 12
    assert (
        gates.point_pass == ~((gates.language == "en") & (gates.wording == "belief"))
    ).all()
    assert (gates.format_flag == (gates.language == "zh")).all()
    for task, n in (("factorial", 384), ("swap", 192)):
        g = gates.loc[gates.task == task]
        assert g.A_pairs.eq(n).all() and g.B_both.eq(n).all()
        assert g.B_four_correct.eq(n // 2).all()
    pairs = results["by-contrast"]
    assert len(pairs) == 72 and pairs.pairs.eq(96).all()
    assert pairs.loc[pairs.task == "swap", "other_stable"].isna().all()
    assert pairs.loc[pairs.task == "factorial", "other_stable"].eq(96).all()
    assert pairs.both_argmax.eq(96).all()
    assert results["accuracy"].ties.sum() == ties.sum()
    assert results["by-direction"].pairs.sum() == len(results["pairs"]) == 6912
    with pytest.raises(ValueError, match="Incomplete panel"):
        panel.summarize(perfect.iloc[1:])


@pytest.mark.parametrize("split", ["fit", "dev"])
def test_local_token_boundaries(panel, split):
    if not (panel.apertus.DEST / "tokenizer.json").exists():
        pytest.skip("Apertus tokenizer not staged locally")
    tok = panel.apertus.tokenizer()
    rows = panel.prepare(tok, split)
    assert len(rows) == 13824
    assert all(r["story_tokens"] < r["tokens"] <= 512 for r in rows)
    assert len({i for r in rows for i in r["code_ids"]}) == 6


def test_cpu_scores_and_resume(panel, tmp_path):
    from itertools import islice
    from types import SimpleNamespace

    import torch

    rows = list(islice(panel.prompts("dev"), 50))
    for row in rows:
        row.update(ids=[1, 2, 3], code_ids=[4, 5])

    class Dummy:
        device = "cpu"
        calls = 0

        def __call__(self, input_ids, **kwargs):
            self.calls += 1
            logits = torch.zeros(len(input_ids), 1, 7)
            logits[:, :, 5] = 1
            logits[:, :, 6] = 2
            return SimpleNamespace(logits=logits)

    tok = SimpleNamespace(pad_token_id=0, decode=lambda ids: "outside")
    net = Dummy()
    first = panel.run(net, tok, rows, tmp_path)
    assert not first.top_correct.any() and not first.top_in_colors.any()
    assert first.pred.tolist() == [r["codes"][1] for r in rows]
    assert first.outside.gt(0.5).all()
    second = panel.run(net, tok, rows, tmp_path)
    pd.testing.assert_frame_equal(first, second)
    assert net.calls == 2
    first.to_parquet(tmp_path / "test.parquet", index=False)
    assert (
        pd.read_parquet(tmp_path / "test.parquet").render_id.tolist()
        == first.render_id.tolist()
    )


@pytest.mark.parametrize("literal", [False, True])
def test_viewpoint_rephrasing_preserves_story_and_query(panel, literal):
    from experiments import role_viewpoint

    for a, b in zip(
        panel.prompts("dev"), role_viewpoint.prompts("dev", literal), strict=True
    ):
        if a["query"] not in ("A", "B"):
            assert a == b
            continue
        for field in (
            "story",
            "access",
            "query",
            "world_id",
            "gold",
            "codes",
            "order",
            "language",
        ):
            assert a[field] == b[field]
        assert (
            a["render_id"] != b["render_id"]
            and a["prompt_checksum"] != b["prompt_checksum"]
        )
        name = panel.NAMES[b["language"]].split()[b["roles"]["AB".index(b["query"])]]
        assert b["text"].startswith(a["story"])
        assert b["text"][len(b["story"]) :].count(name) == 1
