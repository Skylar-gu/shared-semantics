"""CPU checks for the base-model prompt and pilot-only competence gates."""

import hashlib
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from shared_computation.generate import LANGUAGES, worlds
from shared_computation.render import NAMES, VISIBILITY, render


@pytest.fixture(scope="module")
def screen():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path(__file__).resolve().parents[1]))
        from experiments import apertus

        return apertus


def test_apertus_pilot_pairs_and_offsets(screen):
    records = {w["world_id"]: w for w in worlds(30)}
    rows = list(screen.panel())
    assert len(rows) == len({r["render_id"] for r in rows}) == 2304
    assert {r["world_id"] for r in rows} == set(records)
    counts, groups = Counter(), {}
    for r in rows:
        lang, q, v, condition = r["language"], r["query"], r["visible"], r["template"]
        w = records[r["world_id"]]
        assert w["split"] == "pilot"
        base = render(w, lang, "explicit", q, v)
        assert r["gold"] == " " + base["gold"]
        assert r["codes"] == [" " + c for c in base["codes"]]
        assert r["code_to_index"][r["gold"]] == w["variants"][str(int(v))]["answers"][q]
        prefix = screen.demonstrations(lang) if condition == "two" else ""
        assert r["text"] == prefix + base["text"] + "\n" + screen.CUE[lang]
        assert hashlib.sha256(r["text"].encode()).hexdigest() == r["prompt_checksum"]
        for role, (a, b) in r["spans"].items():
            assert r["text"][a:b] == base["text"][slice(*base["spans"][role])]
        counts[condition, lang, q, v] += 1
        groups.setdefault((r["world_id"], condition, lang, q), {})[v] = r
    assert counts == {
        (c, l, q, v): 96
        for c in ["zero", "two"]
        for l in LANGUAGES
        for q in ["observer", "physical"]
        for v in [True, False]
    }
    for (*_, q), pair in groups.items():
        assert pair[True]["codes"] == pair[False]["codes"]
        assert (pair[True]["gold"] != pair[False]["gold"]) == (q == "observer")


def test_apertus_demos_are_one_constructed_visibility_pair(screen):
    for lang in LANGUAGES:
        demos = screen.demonstrations(lang)
        assert not any(name in demos for name in NAMES[lang].split()[:4])
        examples = demos.rstrip().split("\n\n")
        assert len(examples) == 2
        normalized = []
        for example, cue, gold in zip(
            examples, VISIBILITY["explicit"][lang], "HG", strict=True
        ):
            story, answer = example.rsplit("\n", 1)
            assert answer == screen.CUE[lang] + " " + gold
            assert story.count(cue) == 1
            assert all(f"{code}: " in story for code in "GHI")
            normalized.append(story.replace(cue, "*"))
        assert normalized[0] == normalized[1]


def test_apertus_thresholds_and_incomplete_pairs(screen):
    table = pd.DataFrame(
        [
            {
                "condition": c,
                "language": l,
                "query": q,
                "correct": 154,
                "both": 72,
                "n": 192,
                "pairs": 96,
            }
            for c in ["zero", "two"]
            for l in LANGUAGES
            for q in ["observer", "physical"]
        ]
    )
    assert all(screen.gates(table).values())
    table.loc[0, "both"] = 71
    table.loc[3, "correct"] = 153
    table.loc[4, "correct"] = 153
    assert screen.gates(table) == {
        f"{c}-{l}": c == "two" for c in ["zero", "two"] for l in LANGUAGES
    }
    table.loc[0, "pairs"] = 95
    with pytest.raises(ValueError, match="Incomplete"):
        screen.gates(table)


def test_apertus_tokenization_if_staged(screen):
    if not (screen.DEST / "snapshot.json").is_file():
        pytest.skip("Optional pinned Apertus snapshot is not staged")
    report = screen.validate(screen.tokenizer())
    assert report == {
        "count": 2304,
        "min": 82,
        "max": 302,
        "codes": dict(
            zip(
                [" " + c for c in "ABCDEF"],
                [1349, 1398, 1359, 1407, 1436, 1439],
                strict=True,
            )
        ),
    }
