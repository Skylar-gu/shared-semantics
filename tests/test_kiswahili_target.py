from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from shared_computation import african
from shared_computation.generate import worlds


@pytest.fixture(scope="module")
def panel():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path("experiments").resolve()))
        from kiswahili_target import panels

        return list(panels(30))


def test_matched_sw_target(panel):
    records = {w["world_id"]: w for w in worlds(30)}
    assert (
        len(panel)
        == len({r["text"] for r in panel})
        == len({r["render_id"] for r in panel})
        == 1920
    )
    letters, questions = Counter(), Counter()
    for r in panel:
        w = records[r["world_id"]]
        q, text, vis = r["query"], r["text"], r["visible"]
        direct = q == "visibility"
        base = african.render(w, "sw", "observer" if direct else q, vis)
        assert r["codes"] == base["codes"]
        assert r["prompt_checksum"] == sha256(text.encode()).hexdigest()
        assert (
            r["code_to_index"][r["gold"]] == w["variants"][str(int(vis))]["answers"][q]
        )
        assert text.endswith("\nAnswer with one option letter only.")
        spans = {k: text[a:b] for k, (a, b) in r["spans"].items()}
        for k, (a, b) in base["spans"].items():
            if direct and k == "query.item":
                assert k not in spans
            else:
                assert spans[k] == base["text"][a:b]
        if direct:
            assert (
                text.splitlines()[2] == f"Je, {spans['observer']} aliona kilichotokea?"
            )
            assert f"{r['gold']}: {'Ndiyo' if vis else 'Hapana'}" in text
            letters[r["cue"], vis, r["gold"]] += 1
        else:
            assert r["choice_order"] == base["choice_order"]
            assert r["gold"] == base["gold"]
            orig = base["text"]
            if r["cue"] == "item":
                obj = spans["object"]
                assert spans["cue.object"] == obj
                verb = "ukihamishwa" if obj == "ufunguo" else "ikihamishwa"
                orig = orig.replace("kitendo hicho", f"{obj} {verb}")
            if q != "physical":
                orig = orig.replace("anafikiri", r["belief_verb"])
            assert text.rsplit("\n", 1)[0] == orig
        questions[r["template"], q] += 1
    assert len(letters) == 24 and set(letters.values()) == {16}
    assert len(questions) == 10 and set(questions.values()) == {192}


def test_sw_target_pairing(panel):
    for missed, seen in zip(panel[::2], panel[1::2], strict=True):
        assert not missed["visible"] and seen["visible"]
        assert missed["text"].replace(" hakuona ", " aliona ") == seen["text"]
        assert (missed["gold"] != seen["gold"]) == (
            missed["query"] in ("observer", "visibility")
        )
        assert missed["choice_order"] == seen["choice_order"]
