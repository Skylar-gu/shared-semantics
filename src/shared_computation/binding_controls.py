"""One-factor-at-a-time controls for the French, English and Mandarin overlap question."""

import hashlib
from itertools import product

from . import french_binding as design
from . import holdout

FORMS = ("base", "letters", "order", "facts", "empty_first", "empty_last")
QUERIES = design.QUERIES
MARKER = {"en": ". Then ", "fr": ". Ensuite, ", "zh": "。随后，"}
EMPTY = {
    "en": "{box} was empty.",
    "fr": "{box} était vide.",
    "zh": "{box}是空的。",
}


def rotate(seq, step):
    return seq[step:] + seq[:step]


def variant(parent, shared, form):
    if form not in FORMS:
        raise ValueError("Invalid control")
    w = design.change(parent, False, False, False, shared)
    w["world_id"] = w["parent"] + f"-{form}-{int(shared)}"
    w["form"] = form
    step = 1 if int(w["parent"][-3:]) % 2 else -1
    if form in ("letters", "order"):
        w["codes"] = rotate(w["codes"], step)
    if form == "order":
        w["choice_order"] = rotate(w["choice_order"], step)
    return w


def render(w, lang, q, v):
    form = w["form"]
    view = w
    if form == "facts":
        view = {
            **w,
            "objects": w["objects"][::-1],
            "initial": w["initial"][::-1],
            "variants": {},
        }
        for k, r in w["variants"].items():
            e = r["events"][0]
            # Renumber the two positions for display, keeping the physical event.
            view["variants"][k] = {**r, "events": [{**e, "object": 1 - e["object"]}]}
    row = holdout.render(view, lang, q, v)
    if form.startswith("empty_"):
        box = holdout.BOXES[lang][w["locations"][3 - sum(w["initial"])]]
        clause = EMPTY[lang].format(box=box[0].upper() + box[1:])
        text = row["text"]
        start = (
            text.index("\n") + 1
            if form == "empty_first"
            else text.index(MARKER[lang]) + 1
        )
        space = "" if lang == "zh" else " "
        added = clause + space if form == "empty_first" else space + clause
        text = text[:start] + added + text[start:]
        for key, (a, b) in row["spans"].items():
            if a >= start:
                row["spans"][key] = [a + len(added), b + len(added)]
            elif b > start:
                raise ValueError("Inserted inside a span")
        row.update(text=text, prompt_checksum=hashlib.sha256(text.encode()).hexdigest())
    return row


def panel(lang):
    pools, links = holdout.panel(93)
    worlds = [
        variant(parent, shared, form)
        for form, shared, parent in product(
            FORMS, (False, True), pools["recipient"][48:]
        )
    ]
    rows = [
        render(w, lang, q, v) for w, v, q in product(worlds, (False, True), QUERIES)
    ]
    return worlds, {w["world_id"]: links[w["parent"]] for w in worlds}, rows
