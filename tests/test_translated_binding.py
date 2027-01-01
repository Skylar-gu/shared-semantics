from itertools import product

import pytest

from shared_computation import holdout
from shared_computation import translated_binding as tb


@pytest.mark.parametrize("lang", ["en", "zh", "fr"])
def test_same_world_layouts_and_object_identities(lang):
    worlds, links, texts = tb.panel(lang)
    reference, matches = holdout.panel(93)
    assert len(links) == len(worlds) == 768
    assert len({r["text"] for r in texts}) == 3072
    nouns = [
        *holdout.ITEMS[lang],
        {"en": "the pearl", "zh": "珍珠", "fr": "la perle"}[lang],
    ]
    anchors = 0
    for i, w in enumerate(worlds):
        p = reference["recipient"][int(w["parent"][-3:])]
        assert links[w["world_id"]] == matches[p["world_id"]]
        for j, (v, q) in enumerate(product((False, True), tb.QUERIES)):
            r = texts[4 * i + j]

            def span(key, row=r):
                return row["text"][slice(*row["spans"][key])]

            e = w["variants"][str(int(v))]["events"][0]
            m, o = e["mover"], e["object"]
            assert (
                span("observer")
                == span("agent")
                == holdout.NAMES[lang][w["agents"][1 - m]]
            )
            assert span("object") == nouns[w["objects"][o]]
            assert span("item") == nouns[w["objects"][o if q == "observer" else 1 - o]]
            assert span("visibility") == holdout.CUES[lang][v]
            assert (
                span("destination")
                == holdout.BOXES[lang][w["locations"][e["destination"]]]
            )
            assert (
                r["code_to_index"][r["gold"]]
                == w["variants"][str(int(v))]["answers"][q]
            )
            anchors += r["text"] == holdout.render(p, lang, q, v)["text"]
    assert anchors == 192
