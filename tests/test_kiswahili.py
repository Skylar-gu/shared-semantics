from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from shared_computation import african
from shared_computation.generate import worlds


@pytest.fixture(scope="module")
def rows():
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(Path("experiments").resolve()))
        from kiswahili import panels

        return list(panels(30))


def test_matched_pilot(rows):
    assert len(rows) == len({r["render_id"] for r in rows}) == 3840
    assert len({r["text"] for r in rows}) == len(rows)
    records = {w["world_id"]: w for w in worlds(30)}
    counts = Counter()
    for r in rows:
        vis, query = r["visible"], r["query"]
        w = records[r["world_id"]]
        base = african.render(w, "sw", query, vis)
        for key in ("codes", "code_to_index", "gold", "query_agent", "query_object"):
            assert r[key] == base[key]
        text = r["text"]
        assert sha256(text.encode()).hexdigest() == r["prompt_checksum"]
        body, instruction = text.rsplit("\n", 1)
        assert (
            instruction
            == {
                "sw": "Jibu kwa herufi moja tu.",
                "en": "Answer with one option letter only.",
            }[r["reminder_language"]]
        )
        assert body.splitlines()[-2:] == base["text"].splitlines()[-2:]
        if r["story"] == "original":
            assert body == base["text"]
        for role, (a, b) in base["spans"].items():
            if role.endswith("visibility"):
                continue
            start, end = r["spans"][role]
            assert text[start:end].lower() == base["text"][a:b].lower()
        counts[r["template"], query, vis] += 1
    assert counts == {
        (f"{story}-{lang}", q, v): 96
        for story in ("original", "short", "named")
        for lang in ("sw", "en")
        for q in african.QUERIES
        if story != "original" or q in ("observer", "physical")
        for v in (False, True)
    }


def test_minimal_contrasts(rows):
    pairs, reminders, cues = {}, {}, {}
    for r in rows:
        key = r["world_id"], r["query"]
        text = r["text"]
        a, b = r["spans"]["visibility"]
        named = r["story"] == "named"
        assert (
            text[a:b]
            == (("hakumwona", "alimwona") if named else ("hakuona", "aliona"))[
                r["visible"]
            ]
        )
        if named:
            for role in ("mover", "object"):
                first = text[slice(*r["spans"][role])]
                assert text[slice(*r["spans"]["cue." + role])] == first
        if r["story"] != "original":
            end = r["spans"]["event_end"][0]
            masked = text[:a] + text[end:]
            assert (
                cues.setdefault((key, r["reminder_language"], r["visible"]), masked)
                == masked
            )
        prefix = text.rsplit("\n", 1)[0]
        assert reminders.setdefault((key, r["story"], r["visible"]), prefix) == prefix
        pair = pairs.setdefault((key, r["template"]), {})
        pair[r["visible"]] = text[:a] + text[b:], r["gold"]
    for ((_, query), _), pair in pairs.items():
        assert pair[False][0] == pair[True][0]
        assert (pair[False][1] != pair[True][1]) == (query == "observer")
