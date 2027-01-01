from collections import Counter
from hashlib import sha256
from unicodedata import is_normalized

import pytest

from shared_computation.african import (
    BOX,
    COLORS,
    LANGUAGES,
    NAMES,
    OBJECTS,
    QUERIES,
    panel,
    render,
)
from shared_computation.generate import worlds


def test_pilot_alignment():
    cases = panel(30)
    assert (
        len(cases)
        == len({r["render_id"] for r in cases})
        == len({r["text"] for r in cases})
        == 2304
    )
    records = {w["world_id"]: w for w in worlds(30)}
    counts = Counter()
    for r in cases:
        w = records[r["world_id"]]
        lang = r["language"]
        q = r["query"]
        e = w["variants"][str(int(r["visible"]))]["events"][0]
        m, o = e["mover"], e["object"]
        agent = None if q == "physical" else (m if q == "mover" else 1 - m)
        obj = 1 - o if q == "unrelated" else o
        assert (r["query_agent"], r["query_object"]) == (agent, obj)
        assert r["codes"] == w["codes"] and r["choice_order"] == w["choice_order"]
        # Compute labels from first principles, independently of saved simulator answers.
        destination = (
            e["destination"]
            if (q in ("mover", "physical") or (q == "observer" and e["visible"]))
            else w["initial"][obj]
        )
        assert r["code_to_index"][r["gold"]] == destination
        text = r["text"]
        assert is_normalized("NFC", text)
        assert r["prompt_checksum"] == sha256(text.encode()).hexdigest()
        spans = {key: text[a:b] for key, (a, b) in r["spans"].items()}
        assert spans["mover"] == NAMES[lang][w["agents"][m]]
        assert spans["observer"] == NAMES[lang][w["agents"][1 - m]]
        if agent is not None:
            assert spans["query.agent"] == NAMES[lang][w["agents"][agent]]
        else:
            assert "query.agent" not in spans
        assert spans["object"] == OBJECTS[lang][w["objects"][o]]
        assert spans["query.item"] == OBJECTS[lang][w["objects"][obj]]
        assert spans["destination"] == BOX[lang].format(
            COLORS[lang][w["locations"][e["destination"]]]
        )
        assert all(
            spans[role] == spans["event1." + role]
            for role in [
                "mover",
                "object",
                "destination",
                "observer",
                "visibility",
                "event_end",
            ]
        )
        counts[lang, q, r["visible"], r["gold"]] += 1
    assert all(
        counts[l, "observer", v, c] == 16
        for l in LANGUAGES
        for v in [True, False]
        for c in "ABCDEF"
    )


def test_exact_visible_contrasts_and_scope():
    for w in worlds(30):
        for l in LANGUAGES:
            for q in QUERIES:
                a, b = [render(w, l, q, v) for v in [False, True]]
                assert (a["gold"] != b["gold"]) == (q == "observer")

                def mask(r):
                    i, j = r["spans"]["visibility"]
                    return r["text"][:i] + r["text"][j:], r["text"][i:j]

                prefix, neg = mask(a)
                other, pos = mask(b)
                assert prefix == other and neg != pos
                if l == "sw":
                    assert (neg, pos) == ("hakuona", "aliona")
                elif l == "yo":
                    assert (neg, pos) == ("kò rí", "rí")
                else:
                    assert neg.endswith(" ba") and not pos.endswith(" ba")
    with pytest.raises(ValueError):
        render(worlds(30, moves=2)[0], "ha", "observer", True)
    with pytest.raises(ValueError):
        render({**worlds(30)[0], "split": "test"}, "yo", "observer", True)
