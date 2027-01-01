from copy import deepcopy
from hashlib import sha256
from itertools import product

import pytest

from shared_computation import african, render
from shared_computation.generate import worlds
from shared_computation.prompt_panel import LANGUAGES, LINES, prompt, record
from shared_computation.splits import build_split


@pytest.fixture(scope="module")
def stories():
    return build_split(32, "dev"), build_split(30, "fit")


@pytest.mark.parametrize("lang", LANGUAGES)
def test_pilot_text_parity(lang):
    for w, query, seen in product(worlds(30), ("observer", "physical"), (False, True)):
        old = (
            african.render(w, lang, query, seen)
            if lang in african.LANGUAGES
            else render.render(w, lang, "explicit", query, seen)
        )
        for arm, suffix in [
            ("original", ""),
            ("reminder", "\nAnswer with one option letter only."),
        ]:
            new = record(w, lang, query, seen, arm)
            assert new["text"] == old["text"] + suffix
            for key in ["gold", "codes", "spans", "code_to_index", "choice_order"]:
                assert new[key] == old[key]


@pytest.mark.parametrize("lang", LANGUAGES)
def test_dev_prompt_pairs(stories, lang):
    dev, _ = stories
    eligible = [w for w in dev if len(w["variants"]["0"]["events"]) == 1]
    assert len(eligible) == 56
    for w, query in product(eligible, african.QUERIES):
        unseen, seen = [record(w, lang, query, v, "reminder") for v in (False, True)]
        assert (unseen["gold"] != seen["gold"]) == (query == "observer")
        assert unseen["choice_order"] == seen["choice_order"] == w["choice_order"]
        assert unseen["codes"] == seen["codes"] == w["codes"]
        masked = []
        for r in (unseen, seen):
            a, b = r["spans"]["visibility"]
            masked.append(r["text"][:a] + r["text"][b:])
        assert masked[0] == masked[1]


@pytest.mark.parametrize("lang,query", list(product(LANGUAGES, african.QUERIES)))
def test_examples_and_boundaries(stories, lang, query):
    dev, fit = stories
    w = dev[0]
    examples = [(fit[0], False), (fit[1], True)]
    before = deepcopy((w, examples))
    original = prompt(w, lang, query, False, "original")
    assert prompt(w, lang, query, False, "letter") == original + "\n" + LINES[lang][1]
    assert prompt(w, lang, query, False, "word") == original + "\n" + LINES[lang][2]
    prefix = ""
    for ex, seen in examples:
        value = ex["variants"][str(int(seen))]["answers"][query]
        code = ex["codes"][ex["choice_order"].index(value)]
        prefix += prompt(ex, lang, query, seen, "local") + "\n" + code + "\n\n"
    for visible in (False, True):
        base = record(w, lang, query, visible, "local")
        result = record(w, lang, query, visible, "fewshot", examples)
        assert result["text"] == prefix + base["text"]
        assert result["text"].count(LINES[lang][0]) == 3
        if lang != "en":
            assert "Answer with" not in result["text"]
        assert result["gold"] == base["gold"]
        assert result["prompt_checksum"] == sha256(result["text"].encode()).hexdigest()
        assert (
            result["render_id"]
            != record(w, lang, query, visible, "fewshot", reversed(examples))[
                "render_id"
            ]
        )
        for key, (a, b) in base["spans"].items():
            assert result["spans"][key] == [len(prefix) + a, len(prefix) + b]
    assert (w, examples) == before


def test_reject_leaks_and_bad_arms(stories):
    dev, fit = stories
    demo = (fit[0], False)
    for w, arm, examples in [
        (dev[0], "fewshot", []),
        (dev[0], "original", [demo]),
        (dev[0], "unknown", []),
        (dev[0], "fewshot", [(dev[1], True)]),
        (dev[0], "fewshot", [demo, demo]),
        (fit[0], "fewshot", [demo]),
        (worlds(30)[0], "fewshot", [demo]),
        ({**dev[0], "split": "test"}, "original", []),
        (dev[8], "original", []),
        ({**dev[0], "objects": [-1, 0]}, "original", []),
    ]:
        with pytest.raises(ValueError):
            prompt(w, "sw", "observer", True, arm, examples)
    with pytest.raises(ValueError):
        african.render(dev[0], "sw", "observer", True)
