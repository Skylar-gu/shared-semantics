"""Linked French object and observer name substitutions on seed-93 development data."""

import hashlib
from copy import deepcopy
from itertools import product

from . import holdout
from .world import answers, replay

# bouchon → ruban, peigne → bouton, bille → coquillage would change gender.
# Use a separate feminine label in the replacement vocabulary.
OBJECTS = {4: 0, 5: 3, 6: 16, 7: 1}
NAMES = {i: i - 4 for i in range(4, 8)}
QUERIES = ("observer", "unrelated")
FACTORS = ("moved", "stationary", "observer", "shared")


def change(parent, moved, stationary, observer, shared):
    if (
        parent["split"] != "dev"
        or parent["side"] != "recipient"
        or parent["seed"] != 93
    ):
        raise ValueError("Wrong development panel")
    w = deepcopy(parent)
    e = parent["variants"]["0"]["events"][0]
    m, o = e["mover"], e["object"]
    if moved:
        w["objects"][o] = OBJECTS[w["objects"][o]]
    if stationary:
        w["objects"][1 - o] = OBJECTS[w["objects"][1 - o]]
    if observer:
        w["agents"][1 - m] = NAMES[w["agents"][1 - m]]
    dest = w["initial"][1 - o] if shared else 3 - sum(w["initial"])
    w["parent"] = parent["world_id"]
    w["factors"] = dict(
        zip(FACTORS, (moved, stationary, observer, shared), strict=True)
    )
    w["world_id"] += "-bind-" + "".join(str(int(v)) for v in w["factors"].values())
    for v in (False, True):
        events = [{**e, "visible": v, "destination": dest}]
        states = replay(w["initial"], events)
        w["variants"][str(int(v))] = {
            "events": events,
            "states": states,
            "answers": answers(states, events),
        }
    return w


def render(w, q, v):
    # The historical renderer has no feminine noun among its first four
    # entries. This equal-length substitution retains every character span.
    if 16 not in w["objects"]:
        return holdout.render(w, "fr", q, v)
    view = {**w, "objects": [6 if k == 16 else k for k in w["objects"]]}
    row = holdout.render(view, "fr", q, v)
    text = row["text"].replace("la bille", "la perle")
    if len(text) != len(row["text"]) or text == row["text"]:
        raise ValueError("Invalid replacement")
    row.update(text=text, prompt_checksum=hashlib.sha256(text.encode()).hexdigest())
    return row


def panel():
    pools, matches = holdout.panel(93)
    worlds, links, rows = [], {}, []
    for factors in product((False, True), repeat=4):
        for parent in pools["recipient"][48:]:
            w = change(parent, *factors)
            worlds.append(w)
            links[w["world_id"]] = matches[w["parent"]]
            for v, q in product((False, True), QUERIES):
                rows.append(render(w, q, v))
    return worlds, links, rows
