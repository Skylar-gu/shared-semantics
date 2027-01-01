"""Equivalent prompts in six display orders, using seed-147 Mandarin object IDs."""

import hashlib
from itertools import permutations, product

from . import fresh_mandarin, holdout
from .selective import QUERIES

ORDERS = tuple(permutations(range(3)))
LANGS = ("en", "fr", "zh")
NAMES = {
    "en": ["Yun", "Peng", "Lei", "Bin", "Na", "Yu", "Lan", "Jun", "Ping", "Dong", "Xue", "Gang", "Ning", "Cheng", "Qin", "Yi"],
    "fr": ["Yun", "Peng", "Lei", "Bin", "Na", "Yu", "Lan", "Jun", "Ping", "Dong", "Xue", "Gang", "Ning", "Cheng", "Qin", "Yi"],
    "zh": fresh_mandarin.NAMES,
}
ITEMS = {
    "en": [
        "the watch",
        "the belt",
        "the eraser",
        "the harmonica",
        "the toothbrush",
        "the hair clip",
        "the coin",
        "the building block",
        "the towel",
        "the roll of tape",
        "the key",
        "the paper boat",
        "the spoon",
        "the bookmark",
        "the hair tie",
        "the pair of glasses",
    ],
    "fr": [
        "la montre",
        "la ceinture",
        "la gomme",
        "l’harmonica",
        "la brosse à dents",
        "la barrette",
        "la pièce de monnaie",
        "le cube de construction",
        "la serviette",
        "le rouleau de ruban adhésif",
        "la clé",
        "le bateau en papier",
        "la cuillère",
        "le marque-page",
        "l’élastique à cheveux",
        "la paire de lunettes",
    ],
    "zh": fresh_mandarin.ITEMS,
}


def render(w, lang, q, v):
    if lang == "zh":
        return fresh_mandarin.render(w, q, v)
    r = holdout.render(w, lang, q, v)
    replacements = {
        **dict(zip(holdout.NAMES[lang], NAMES[lang], strict=True)),
        **dict(zip(holdout.ITEMS[lang], ITEMS[lang], strict=True)),
    }
    old = r["text"]
    text = ""
    pos = 0
    for field, (a, b) in sorted(r["spans"].items(), key=lambda x: x[1]):
        if a < pos:
            raise ValueError("Overlapping spans")
        text += old[pos:a]
        start = len(text)
        text += replacements.get(old[a:b], old[a:b])
        r["spans"][field] = [start, len(text)]
        pos = b
    text += old[pos:]
    r.update(text=text, prompt_checksum=hashlib.sha256(text.encode()).hexdigest())
    return r


def panels(lang):
    worlds, links = holdout.panel(147)
    return {
        side: (
            group,
            links if side == "recipient" else {d: w for w, d in links.items()},
            [
                render(w, lang, q, v)
                for w, v, q in product(
                    group,
                    (False, True),
                    QUERIES if side == "recipient" else ["observer"],
                )
            ],
        )
        for side, group in worlds.items()
    }


def reorder(row, order):
    """Only the displayed list changes. Scoring always uses original letter order."""
    stem, choices = row["text"].rsplit("\n", 1)
    parts = choices.split("   ")
    if (
        len(parts) != 3
        or tuple(sorted(order)) != (0, 1, 2)
        or [p.split(": ")[0] for p in parts] != row["codes"]
    ):
        raise ValueError("Expected three original options")
    text = stem + "\n" + "   ".join(parts[i] for i in order)
    return {
        **row,
        "text": text,
        "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
    }
