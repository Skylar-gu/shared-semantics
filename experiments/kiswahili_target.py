"""Post hoc Kiswahili cue × question check, with an independent visibility task."""

import random
from hashlib import sha256
from itertools import permutations

from shared_computation import african
from shared_computation.generate import worlds

REMINDER = "Answer with one option letter only."
DIRECT = ("Ndiyo", "Hapana", "Haijulikani")


def _variant(w, query, seen, cue, verb, direct_order):
    direct = query == "visibility"
    r = african.render(w, "sw", "observer" if direct else query, seen)
    text, spans = r["text"], r["spans"]
    stem = text[: spans["visibility"][1]]
    item = text[slice(*spans["object"])]
    if cue == "item":
        agreement = "u" if item == "ufunguo" else "i"
        spans["cue.object"] = [len(stem) + 1, len(stem) + 1 + len(item)]
        stem += f" {item} {agreement}kihamishwa"
    else:
        stem += " kitendo hicho"
    old_end = spans["event_end"][1]
    spans["event1.event_end"] = spans["event_end"] = [len(stem), len(stem) + 1]
    stem += "."
    if direct:
        agent = text[slice(*spans["observer"])]
        stem += "\nJe, "
        spans["query.agent"] = [len(stem), len(stem) + len(agent)]
        del spans["query.item"]
        order = list(direct_order)
        mapping = dict(zip(w["codes"], order, strict=True))
        answer = w["variants"][str(int(seen))]["answers"]["visibility"]
        text = (
            stem
            + agent
            + " aliona kilichotokea?\n"
            + "   ".join(f"{c}: {DIRECT[i]}" for c, i in mapping.items())
        )
        r.update(
            query_object=None,
            choice_order=order,
            code_to_index=mapping,
            gold=w["codes"][order.index(answer)],
        )
    else:
        shift = len(stem) - old_end
        suffix = text[old_end:]
        if query != "physical":
            suffix = suffix.replace(" anafikiri ", f" {verb} ")
            start, end = spans["query.agent"]
            spans["query.agent"] = [start + shift, end + shift]
            shift += len(verb) - len("anafikiri")
        start, end = spans["query.item"]
        spans["query.item"] = [start + shift, end + shift]
        text = stem + suffix
    text += "\n" + REMINDER
    condition = f"{cue}-{verb}" if verb else cue
    return {
        **r,
        "template": condition,
        "query": query,
        "cue": cue,
        "belief_verb": verb,
        "text": text,
        "render_id": f"{w['world_id']}-sw-target-{condition}-{query}-{int(seen)}",
        "prompt_checksum": sha256(text.encode()).hexdigest(),
    }


def panels(seed):
    # Balance the six yes/no/uncertain orders within each original alphabet.
    rng = random.Random(f"sw-visibility/{seed}")
    orders = {}
    for alphabet in ("ABC", "DEF"):
        orders[alphabet] = list(permutations(range(3))) * 8
        rng.shuffle(orders[alphabet])
    for w in worlds(seed):
        direct_order = orders["".join(w["codes"])].pop()
        for cue in ("generic", "item"):
            queries = [
                ("observer", "anafikiri"),
                ("observer", "anadhani"),
                ("physical", None),
                ("visibility", None),
            ]
            if cue == "item":
                queries.extend([("mover", "anadhani"), ("unrelated", "anadhani")])
            for q, verb in queries:
                for seen in (False, True):
                    yield _variant(w, q, seen, cue, verb, direct_order)
