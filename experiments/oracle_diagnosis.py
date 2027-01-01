"""Development-only repeated moves, with matched human and display queries."""

import argparse
import json
import random
from collections import defaultdict
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
from string import Formatter

import numpy as np

from shared_computation.render import MOVE, QUESTIONS, VISIBILITY, vocabulary
from shared_computation.splits import build_split
from shared_computation.world import alternatives

INTRO = {
    "observer": {
        "en": "The boxes are opaque. Anyone watching a move sees only the item being moved and its new box. Nobody shares information. Answer with a single letter.\n{first} and {second} both know the starting locations",
        "fr": "Les boîtes sont opaques. Quand on voit un déplacement, on voit seulement l’objet déplacé et sa boîte de destination. Personne ne communique d’informations. Réponds par une seule lettre.\n{first} et {second} connaissent les positions de départ",
        "zh": "盒子都不透明。看到某次移动的人只能看到被移动的物品和它被放入的盒子。两人不交换信息。请只回答一个字母。\n{first}和{second}都知道最初的位置",
    },
    "display": {
        "en": "A screen lists one box per item. It updates an item’s location only when it registers a move of that item. Answer with a single letter.\nThe screen initially shows the correct locations",
        "fr": "Un écran indique une boîte par objet. Il ne met à jour la position d’un objet que lorsqu’il enregistre un déplacement de cet objet. Réponds par une seule lettre.\nAu départ, l’écran indique les positions exactes",
        "zh": "屏幕显示每件物品所在的盒子。只有记录到某件物品的移动时，屏幕才会更新该物品的位置。请只回答一个字母。\n屏幕最初显示的位置都是正确的",
    },
}
START = {
    "en": ": {obj0} is in {loc0} and {obj1} is in {loc1}.",
    "fr": " : {obj0} est dans {loc0} et {obj1} est dans {loc1}.",
    "zh": "：{obj0}在{loc0}里，{obj1}在{loc1}里。",
}
SCREEN = {
    "en": (
        "The screen",
        ("does not register", "registers"),
        "Which box does the screen now list for {item}?",
    ),
    "fr": (
        "L’écran",
        ("n’enregistre pas", "enregistre"),
        "Quelle boîte l’écran indique-t-il maintenant pour {item} ?",
    ),
    "zh": ("屏幕", ("没有记录到", "记录到了"), "屏幕现在显示{item}在哪个盒子里？"),
}


def histories(seed):
    """Reuse identities, starting boxes and final mover/object, not sampled moves."""
    rng = random.Random(f"oracle/{seed}")
    orders = {}
    for w in build_split(seed, "dev"):
        events = w["variants"]["0"]["events"]
        if len(events) != 3:
            continue
        mover, obj = events[-1]["mover"], events[-1]["object"]
        roles = mover, obj
        if roles not in orders:
            # Each of the four roles occurs 12 times. Balance answer codes
            # within each by rotating through the six relative choice orders.
            choices = list(product(("GHI", "JKL"), permutations(range(3))))
            layouts = list(product(range(3), (False, True))) * 2
            rng.shuffle(choices)
            rng.shuffle(layouts)
            orders[roles] = list(zip(choices, layouts, strict=True))
        (codes, order), (slot, reverse) = orders[roles].pop()
        spare = 3 - sum(w["initial"])
        route = [w["initial"][obj], spare, w["initial"][1 - obj]]
        if reverse:
            route[1:] = route[2], route[1]
        yield {
            **w,
            "world_id": w["world_id"] + "-repeat",
            "mover": mover,
            "target": obj,
            "slot": slot,
            "route": route,
            "codes": list(codes),
            "choice_order": [route[i] for i in order],
        }


def render(w, events, lang, domain, physical, predictions):
    names, items, boxes = vocabulary(w, lang)
    m, obj = w["mover"], w["target"]
    observer, cues, question = SCREEN[lang]
    if domain == "observer":
        observer, cues = names[1 - m], VISIBILITY["explicit"][lang]
        question = QUESTIONS[lang]["belief"]
    text, spans = "", {}

    def add(pattern, prefix="", **fields):
        nonlocal text
        for literal, key, _, _ in Formatter().parse(pattern):
            text += literal
            if key:
                spans[prefix + key] = [len(text), len(text) + len(fields[key])]
                text += fields[key]

    a, b = w["mention_order"]
    x, y = w["initial"]
    add(
        INTRO[domain][lang] + START[lang],
        first=names[a],
        second=names[b],
        obj0=items[0],
        obj1=items[1],
        loc0=boxes[x],
        loc1=boxes[y],
    )
    for i, e in enumerate(events, 1):
        add(
            MOVE[lang],
            f"event{i}.",
            mover=names[m],
            object=items[e["object"]],
            destination=boxes[e["destination"]],
            observer=observer,
            visibility=cues[e["visible"]],
            event_end="。" if lang == "zh" else ".",
        )
    if physical:
        question = QUESTIONS[lang]["physical"]
    add("\n" + question, "query.", agent=observer, item=items[obj])
    mapping = dict(zip(w["codes"], w["choice_order"], strict=True))
    text += "\n" + "   ".join(f"{c}: {boxes[k]}" for c, k in mapping.items())
    inverse = {k: c for c, k in mapping.items()}
    codes = {k: inverse[v] for k, v in predictions.items()}
    target = [i for i, e in enumerate(events) if e["object"] == obj]
    early, late = [events[i]["visible"] for i in target]
    other = events[w["slot"]]["visible"]
    flags = f"{int(early)}{int(other)}{int(late)}"
    query = "physical" if physical else "location"
    return {
        "world_id": w["world_id"],
        "render_id": f"{w['world_id']}-{lang}-{domain}-{query}-{flags}",
        "language": lang,
        "template": domain,
        "query": query,
        "visible": late,
        "other_visible": flags[:2],
        "flags": flags,
        "event_index": target[1] + 1,
        "distractor_index": w["slot"] + 1,
        "query_object": obj,
        "query_agent": 1 - m if not physical and domain == "observer" else None,
        "initial": w["initial"],
        "events": events,
        "route": w["route"],
        "oracle_codes": codes,
        "gold": codes["recency" if physical else "observed"],
        "codes": w["codes"],
        "choice_order": w["choice_order"],
        "code_to_index": mapping,
        "text": text,
        "spans": spans,
        "prompt_checksum": sha256(text.encode()).hexdigest(),
    }


def panels(seed):
    for w in histories(seed):
        obj, m = w["target"], w["mover"]
        for early, other, late in product((False, True), repeat=3):
            events = [
                {"mover": m, "object": obj, "destination": d, "visible": v}
                for d, v in zip(w["route"][1:], (early, late), strict=True)
            ]
            events.insert(
                w["slot"],
                {
                    "mover": m,
                    "object": 1 - obj,
                    "destination": 3 - sum(w["initial"]),
                    "visible": other,
                },
            )
            predictions = alternatives(w["initial"], events, 1 - m, obj)
            predictions["last_any"] = next(
                (e["destination"] for e in reversed(events) if e["visible"]),
                w["initial"][obj],
            )
            for lang, domain in product(("en", "fr", "zh"), INTRO):
                yield render(w, events, lang, domain, False, predictions)
                if not early and other:
                    yield render(w, events, lang, domain, True, predictions)


def _contrast(records):
    """Match predictions on history; resample the 48 histories as blocks."""
    blocks = defaultdict(list)
    for world, a, b in records:
        blocks[world].append(int(a) - int(b))
    sums = np.array([sum(v) for v in blocks.values()])
    sizes = np.array([len(v) for v in blocks.values()])
    rng = np.random.default_rng(30)
    draws = rng.integers(len(blocks), size=(5000, len(blocks)))
    sample = sums[draws].sum(1) / sizes[draws].sum(1)
    return {
        "n": len(records),
        "worlds": len(blocks),
        "left": sum(a for _, a, b in records),
        "right": sum(b for _, a, b in records),
        "left_only": sum(a and not b for _, a, b in records),
        "right_only": sum(b and not a for _, a, b in records),
        "left_minus_right": float(sums.sum() / sizes.sum()),
        "ci95": np.quantile(sample, [0.025, 0.975]).tolist(),
    }


def _location(rows):
    by_cell = {(r["world_id"], r["flags"]): r for r in rows}
    pairs = defaultdict(list)
    route = {}
    for (w, flags), r in by_cell.items():
        route.setdefault(flags, [0, 0, 0])[
            r["route"].index(r["code_to_index"][r["pred"]])
        ] += 1
        for i, label in enumerate(("early", "distractor", "late")):
            if flags[i] == "1":
                continue
            t = by_cell[w, flags[:i] + "1" + flags[i + 1 :]]
            kind = "changed" if r["gold"] != t["gold"] else "unchanged"
            pairs[f"{label}_{kind}"].append((r, t))
    tests = {}
    for a, b in combinations(sorted(rows[0]["oracle_codes"]), 2):
        tests[f"{a}_vs_{b}"] = _contrast(
            [
                (
                    r["world_id"],
                    r["pred"] == r["oracle_codes"][a],
                    r["pred"] == r["oracle_codes"][b],
                )
                for r in rows
                if r["oracle_codes"][a] != r["oracle_codes"][b]
            ]
        )
    return {
        "choice_counts_by_flags": dict(sorted(route.items())),
        "disagreements": tests,
        "pair_counts": {
            name: {
                "n": len(group),
                "both": sum(a["correct"] and b["correct"] for a, b in group),
                "preserved": sum(a["pred"] == b["pred"] for a, b in group),
            }
            for name, group in pairs.items()
        },
        "distractor_seen_minus_missed": {
            early: _contrast(
                [
                    (r["world_id"], t["correct"], r["correct"])
                    for r, t in pairs["distractor_unchanged"]
                    if r["flags"] == early + "00"
                ]
            )
            for early in ("0", "1")
        },
    }


def summarize(records, seed=30):
    """Check all saved rows against generation before counting any outcomes."""
    expected = {r["render_id"]: r for r in panels(seed)}
    groups = defaultdict(list)
    for row in records:
        r = expected.pop(row["render_id"], None)
        if not r or any(
            row[k] != v for k, v in r.items() if k not in ("text", "spans")
        ):
            raise ValueError(f"Unexpected or duplicate row {row['render_id']}")
        if row["pred"] not in r["codes"] or row["correct"] != (
            row["pred"] == r["gold"]
        ):
            raise ValueError(f"Invalid prediction {row['render_id']}")
        groups[r["language"], r["template"], r["query"]].append(row)
    if expected:
        raise ValueError(f"Missing {len(expected)} predictions")
    report = {}
    for (lang, domain, query), rows in sorted(groups.items()):
        report[f"{lang}_{domain}_{query}"] = {
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "top_correct": sum(r["top_correct"] for r in rows),
            "mean_outside": sum(r["outside"] for r in rows) / len(rows),
            **(_location(rows) if query == "location" else {}),
        }
        if domain == "observer":
            control = {
                (r["world_id"], r["flags"]): r for r in groups[lang, "display", query]
            }
            report[f"{lang}_display_minus_observer_{query}"] = _contrast(
                [
                    (
                        r["world_id"],
                        control[r["world_id"], r["flags"]]["correct"],
                        r["correct"],
                    )
                    for r in rows
                ]
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=30)
    args = parser.parse_args()
    rows = (
        r
        for p in sorted((args.run / "diagnosis").glob("*.json"))
        for r in json.loads(p.read_text())
    )
    print(json.dumps(summarize(rows, args.seed), indent=2))
