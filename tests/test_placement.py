import pytest

from shared_computation.placement import rearrange
from shared_computation.prompt_panel import LANGUAGES, record
from shared_computation.splits import build_split


@pytest.mark.parametrize("lang", LANGUAGES)
def test_block_order(lang):
    w = build_split(74, "dev")[0]
    fit = build_split(30, "fit")
    for query in ("observer", "physical"):
        r = record(w, lang, query, False, "local")
        c = record(w, lang, query, False, "fewshot", [(fit[0], True), (fit[1], False)])
        text = r["text"]
        demos = c["text"].removesuffix("\n\n" + text)
        intro, story, question, options, line = text.splitlines()
        tail = f"{question}\n{options}\n{line}"
        for layout, expected in {
            "between": [intro + "\n" + story + "\n" + demos, tail],
            "after": [text, demos],
            "repeat": [text, demos, tail],
            "repeat_control": [text, tail],
        }.items():
            row = rearrange(r, None if layout == "repeat_control" else c, layout)
            assert row["text"] == "\n\n".join(expected)
            assert row["gold"] == r["gold"]
            assert row["spans"]["event_end"] == r["spans"]["event_end"]
            if layout == "after":
                assert row["text"][-1] in fit[1]["codes"]
