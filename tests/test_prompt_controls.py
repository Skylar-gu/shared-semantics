from pathlib import Path

import pytest


@pytest.fixture
def prompts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from experiments.polarity import panel

    return list(panel())


def test_independent_negation_controls(prompts):
    assert len(prompts) == 2352
    assert len({r["render_id"] for r in prompts}) == 2352
    for i in range(0, len(prompts), 7):
        group = prompts[i : i + 7]
        assert (
            len(
                {
                    (
                        r["world_id"],
                        r["language"],
                        r["visible"],
                        r["gold"],
                        r["text"].splitlines()[-1],
                    )
                    for r in group
                }
            )
            == 1
        )
        for r in group:
            a, b = r["spans"]["predicate"]
            c, d = r["spans"]["end"]
            assert 0 < a < b < c < d and r["text"][c:d] in {".", "。"}
            if r["language"] == "en":
                cue = r["text"][a:b]
                if r["form"] == "reversed":
                    assert cue == ("does not miss" if r["visible"] else "misses")
                if r["form"] == "after":
                    assert cue == ("likes" if r["positive"] else "does not like")
                if r["form"] == "before":
                    assert cue == ("witnesses" if r["visible"] else "misses")
                    assert ("does not like" in r["text"]) != r["positive"]
