from itertools import product

import pytest

from shared_computation import binding_controls as bc
from shared_computation import holdout


@pytest.mark.parametrize("lang", holdout.LANGS)
def test_invariant_answers_and_mention_counts(lang):
    worlds, links, rows = bc.panel(lang)
    assert len(links) == len(worlds) == 576 and len(rows) == 2304
    for i, w in enumerate(worlds):
        form = w["form"]
        for j, (v, q) in enumerate(product((False, True), bc.QUERIES)):
            r = rows[i * 4 + j]
            ref = rows[(i % 96) * 4 + j]
            assert r["code_to_index"][r["gold"]] == ref["code_to_index"][ref["gold"]]
            assert (r["gold"] != ref["gold"]) == (form == "letters")
            assert (
                list(r["code_to_index"].values()) != list(ref["code_to_index"].values())
            ) == (form == "order")
            for key in (
                "item",
                "observer",
                "agent",
                "object",
                "destination",
                "visibility",
            ):
                assert (
                    r["text"][slice(*r["spans"][key])]
                    == ref["text"][slice(*ref["spans"][key])]
                )
            prefix = r["text"][: r["spans"]["destination"][0]].lower()
            labels = [holdout.BOXES[lang][w["locations"][k]] for k in range(3)]
            counts = [prefix.count(label) for label in labels]
            assert sorted(counts) == [int(form.startswith("empty_")), 1, 1]
            if form in ("letters", "order"):
                assert r["text"].rsplit("\n", 1)[0] == ref["text"].rsplit("\n", 1)[0]
            if form == "facts":
                for a, b in (("loc0", "loc1"), ("obj0", "obj1")):
                    assert (
                        r["text"][slice(*r["spans"][a])]
                        == ref["text"][slice(*ref["spans"][b])]
                    )


def test_report_compares_locations_under_rotation(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from box_control_report import decode

    # Same answer letter, different location after a remap.
    record = {"logits": [3, 1, 2], "codes": list("STU"), "pred": "S", "gold": "S"}
    assert decode(record, dict(zip("STU", [1, 0, 2], strict=True)), 1) == (1, False)
    assert decode(record, dict(zip("STU", [0, 2, 1], strict=True)), 0) == (0, False)
    # Different code but same location.
    other = {**record, "pred": "T", "gold": "T", "logits": [1, 3, 3]}
    assert decode(other, dict(zip("STU", [2, 1, 0], strict=True)), 1) == (1, True)
    with pytest.raises(ValueError):
        decode(other, dict(zip("STU", [2, 1, 0], strict=True)), 2)
