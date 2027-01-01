"""Development-only test of event-specific observation edits.

Each two-move history has two base versions of the assay, targeting event 1
or event 2. Both start from the same opposite-visibility story. Each edit
changes just one observation, so its counterpart has matching flags.
"""

from hashlib import sha256

from .render import render
from .splits import build_split
from .world import answers, replay

QUERIES = ("observer", "physical", "mover", "unrelated")


def _adapt(w, event_index, first_seen):
    initial = w["initial"]
    first, second = w["variants"]["0"]["events"]
    mover, obj = second["mover"], second["object"]
    # Preserve the final mover and object. If a changed object makes a
    # destination invalid, cycle to the next box before deriving either edit.
    events = []
    for old, item, seen in [
        (first, 1 - obj, first_seen),
        (second, obj, not first_seen),
    ]:
        dst = old["destination"]
        if dst == initial[item]:
            dst = (dst + 1) % 3
        events.append(
            {"mover": mover, "object": item, "destination": dst, "visible": seen}
        )
    target = event_index - 1
    other = events[1 - target]
    variants = {}
    for value in (False, True):
        seq = [dict(e) for e in events]
        seq[target]["visible"] = value
        history = replay(initial, seq)
        # Query relative to the selected event, reading the final state.
        variants[str(int(value))] = {
            "events": seq,
            "states": history,
            "answers": {**answers(history, [seq[target]]), "visibility": int(not value)},
        }
    # Incorrect answer expected if the OTHER object's visibility were toggled.
    wrong = other["destination"] if not other["visible"] else initial[other["object"]]
    codes = list("GHI" if w["codes"][0] == "A" else "JKL")
    return {
        **w,
        "base_world_id": w["world_id"],
        "world_id": f"{w['world_id']}-binding{event_index}",
        "codes": codes,
        "variants": variants,
        "event_index": event_index,
        "base_visible": events[target]["visible"],
        "wrong_edit_code": codes[w["choice_order"].index(wrong)],
    }


def _row(w, language, visible, query):
    r = render(w, language, "explicit", query, visible)
    if w["event_index"] == 1:
        # The general renderer asks about the final event. Use its question
        # for the first event while keeping the original two-move chronology.
        key = str(int(visible))
        v = w["variants"][key]
        view = {**w, "variants": {key: {**v, "events": v["events"][:1]}}}
        question = render(view, language, "explicit", query, visible)
        end = r["spans"]["event_end"][1]
        cut = question["spans"]["event_end"][1]
        r["text"] = r["text"][:end] + question["text"][cut:]
        r["prompt_checksum"] = sha256(r["text"].encode()).hexdigest()
        r["query_object"] = question["query_object"]
        for role, (a, b) in question["spans"].items():
            if role.startswith("query."):
                r["spans"][role] = [a + end - cut, b + end - cut]
        for role in (
            "mover",
            "object",
            "destination",
            "observer",
            "visibility",
            "event_end",
        ):
            r["spans"][role] = r["spans"]["event1." + role]
    r.update(
        event_index=w["event_index"],
        base_visible=w["base_visible"],
        base_world_id=w["base_world_id"],
    )
    return r


def development_panel(seed, event_index):
    """Return worlds, donor matches and rows for clause.run(..., development=matches)."""
    if event_index not in (1, 2):
        raise ValueError("use event 1 or 2")
    dev = [
        w for w in build_split(seed, "dev") if len(w["variants"]["0"]["events"]) == 2
    ]
    # Each eight-world block traverses all four mover × object assignments.
    worlds = [_adapt(w, event_index, bool(i // 8 % 2)) for i, w in enumerate(dev)]
    matches = {w["world_id"]: worlds[i ^ 1]["world_id"] for i, w in enumerate(worlds)}
    rows = [
        _row(w, lang, v, q)
        for w in worlds
        for lang in ("en", "fr", "zh")
        for v in (False, True)
        for q in QUERIES
    ]
    return worlds, matches, rows


def leakage(records, worlds):
    """Per intervention arm and language, score the unedited observer belief."""
    lookup = {w["world_id"]: w for w in worlds}
    cases = [r for r in records if r["query"] == "unrelated"]
    if len({(r["world_id"], r["visible"]) for r in cases}) != len(cases):
        raise ValueError("expected one condition and language")

    def rates(rows):
        clean = [r for r in rows if r["clean"] == r["gold"] and r["donor_ok"]]
        return {
            "n": len(rows),
            "changed": sum(r["pred"] != r["clean"] for r in rows),
            "eligible": len(clean),
            "eligible_changed": sum(r["pred"] != r["clean"] for r in clean),
            "eligible_wrong_edit": sum(
                r["pred"] == lookup[r["world_id"]]["wrong_edit_code"] for r in clean
            ),
        }

    return {
        name: rates(
            [
                r
                for r in cases
                if (r["visible"] == lookup[r["world_id"]]["base_visible"]) == opposite
            ]
        )
        for name, opposite in (("opposite", True), ("matching", False))
    }
