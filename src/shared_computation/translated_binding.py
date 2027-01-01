"""Preserve the French factorial world IDs in translated and diagnostic runs."""

import hashlib
from itertools import product

from . import french_binding as design
from . import holdout

QUERIES = design.QUERIES
PEARL = {"en": (10, "the pearl"), "zh": (8, "珍珠")}


def render(w, lang, q, v):
    if lang == "fr":
        return design.render(w, q, v)
    if 16 not in w["objects"]:
        return holdout.render(w, lang, q, v)
    # Use an unused same-length placeholder only while assembling character spans.
    placeholder, noun = PEARL[lang]
    if placeholder in w["objects"]:
        raise ValueError("Ambiguous substitution")
    view = {**w, "objects": [placeholder if k == 16 else k for k in w["objects"]]}
    row = holdout.render(view, lang, q, v)
    text = row["text"].replace(holdout.ITEMS[lang][placeholder], noun)
    if len(text) != len(row["text"]) or text == row["text"]:
        raise ValueError("Invalid replacement")
    row.update(text=text, prompt_checksum=hashlib.sha256(text.encode()).hexdigest())
    return row


def panel(lang):
    worlds, links, _ = design.panel()
    rows = [
        render(w, lang, q, v) for w, v, q in product(worlds, (False, True), QUERIES)
    ]
    return worlds, links, rows
