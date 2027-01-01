"""Fresh Qwen development worlds with one independent donor per recipient."""

import hashlib
import random
from itertools import permutations, product
from string import Formatter

from .world import answers, replay

LANGS = ("en", "fr", "zh")
LATIN = "Sabine Alain Miriam Theo Pauline Julien Lydia Pascal Pia Henri Annette Remi Celia Bruno Irene Luc"
NAMES = {
    "en": LATIN.split(),
    "fr": [
        "Sabine",
        "Alain",
        "Myriam",
        "Théo",
        "Pauline",
        "Julien",
        "Lydia",
        "Pascal",
        "Pia",
        "Henri",
        "Annette",
        "Rémi",
        "Célia",
        "Bruno",
        "Irène",
        "Luc",
    ],
    "zh": [
        "小竹",
        "小岩",
        "小霞",
        "小辉",
        "小莲",
        "小亮",
        "小菲",
        "小凯",
        "小燕",
        "小南",
        "小雅",
        "小涛",
        "小慧",
        "小航",
        "小晴",
        "小勇",
    ],
}
ITEMS = {
    "en": [
        "the ribbon",
        "the shell",
        "the magnet",
        "the button",
        "the cork",
        "the comb",
        "the marble",
        "the whistle",
        "the scarf",
        "the dice cup",
        "the glove",
        "the candle",
        "the bracelet",
        "the bell",
        "the sponge",
        "the brush",
    ],
    "fr": [
        "le ruban",
        "le coquillage",
        "l’aimant",
        "le bouton",
        "le bouchon",
        "le peigne",
        "la bille",
        "le sifflet",
        "le foulard",
        "le gobelet à dés",
        "le gant",
        "la bougie",
        "le bracelet",
        "la clochette",
        "l’éponge",
        "la brosse",
    ],
    "zh": [
        "丝带",
        "贝壳",
        "磁铁",
        "纽扣",
        "软木塞",
        "梳子",
        "玻璃珠",
        "哨子",
        "围巾",
        "骰盅",
        "手套",
        "蜡烛",
        "手链",
        "铃铛",
        "海绵",
        "刷子",
    ],
}
BOXES = {
    "en": [
        "the box marked with a " + s
        for s in ("star", "moon", "sun", "tree", "fish", "bird")
    ],
    "fr": [
        "la boîte marquée d’" + s
        for s in (
            "une étoile",
            "une lune",
            "un soleil",
            "un arbre",
            "un poisson",
            "un oiseau",
        )
    ],
    "zh": [f"画着{s}的盒子" for s in ("星星", "月亮", "太阳", "树", "鱼", "鸟")],
}
# No alphabetic labels or case endings are derived by splitting noun phrases.
CUES = {
    "en": ("did not see", "saw"),
    "fr": ("n’a pas vu", "a vu"),
    "zh": ("没有看见", "看见了"),
}
STORY = {
    "en": "Each person knows only about moves they made or saw. Answer with one letter.\nAt first, {first} and {second} both knew that {obj0} was in {loc0} and {obj1} was in {loc1}. Then {mover} moved {object} to {destination}. {observer} {visibility} this move{event_end}",
    "fr": "Chaque personne ne connaît que les déplacements qu’elle a faits ou vus. Réponds par une seule lettre.\nAu départ, {first} et {second} savaient que {obj0} était dans {loc0} et que {obj1} était dans {loc1}. Ensuite, {mover} a mis {object} dans {destination}. {observer} {visibility} ce déplacement{event_end}",
    "zh": "每个人只知道自己做过或亲眼看见的移动。请只回答一个字母。\n起初，{first}和{second}都知道{obj0}在{loc0}里，{obj1}在{loc1}里。随后，{mover}把{object}移到了{destination}里。{observer}{visibility}这次移动{event_end}",
}
QUESTION = {
    "en": (
        "Where does {agent} now think {item} is?",
        "Where is {item} actually located now?",
    ),
    "fr": (
        "D’après {agent}, où se trouve maintenant {item} ?",
        "Où est réellement {item} maintenant ?",
    ),
    "zh": ("{agent}觉得{item}现在在哪个盒子里？", "{item}现在实际在哪个盒子里？"),
}


def panel(seed=93):
    """Four lexical banks × four roles × six starting placements on each side."""
    pools = {}
    for side in ("recipient", "donor"):
        rng = random.Random(f"pictured/{seed}/{side}")
        rows = []
        for bank, mover, obj in product(range(4), range(2), range(2)):
            placements = list(permutations(range(3)))
            orders = placements.copy()
            rng.shuffle(placements)
            rng.shuffle(orders)
            for i, ((x, y, spare), order) in enumerate(
                zip(placements, orders, strict=True)
            ):
                initial = [x, y]
                dst = spare if (i + bank) % 2 else initial[1 - obj]
                # Give each ordered pair of distinct observer codes one slot per group.
                choice = [None] * 3
                for pos, loc in zip(
                    order, (initial[obj], dst, 3 - initial[obj] - dst), strict=True
                ):
                    choice[pos] = loc
                identity = 2 * bank + 8 * (side == "donor")
                group = ((bank // 2) + mover + obj) % 2
                loc = 3 * ((bank + (side == "donor")) % 2)
                variants = {}
                for seen in (False, True):
                    events = [
                        {
                            "mover": mover,
                            "object": obj,
                            "destination": dst,
                            "visible": seen,
                        }
                    ]
                    states = replay(initial, events)
                    variants[str(int(seen))] = {
                        "events": events,
                        "states": states,
                        "answers": answers(states, events),
                    }
                rows.append(
                    {
                        "world_id": f"pictured-dev-{seed}-{side}-{len(rows):03d}",
                        "split": "dev",
                        "side": side,
                        "seed": seed,
                        "agents": [identity, identity + 1],
                        "objects": [identity, identity + 1],
                        "locations": list(range(loc, loc + 3)),
                        "initial": initial,
                        "choice_order": choice,
                        "codes": list(("STU", "VWX")[group ^ (side == "donor")]),
                        "mention_order": [0, 1] if (i + obj + bank) % 2 else [1, 0],
                        "variants": variants,
                    }
                )
        pools[side] = rows
    # Distinct lexical panels and independently randomized latent layouts.
    matches = {
        r["world_id"]: d["world_id"] for r, d in zip(*pools.values(), strict=True)
    }
    validate(pools, matches)
    return pools, matches


def validate(pools, matches):
    recipients, donors = pools["recipient"], pools["donor"]
    by_id = {w["world_id"]: w for w in donors}
    if not (
        len(matches) == len(recipients) == len(by_id) == len(donors) == 96
        and set(matches) == {w["world_id"] for w in recipients}
        and set(matches.values()) == set(by_id)
        and not set(matches).intersection(by_id)
    ):
        raise ValueError("Expected 96 distinct donor and recipient pairs")
    for lang in LANGS:
        for vocabulary, size in [(NAMES, 16), (ITEMS, 16), (BOXES, 6)]:
            if len(vocabulary[lang]) != size or len(set(vocabulary[lang])) != size:
                raise ValueError("Duplicate or split lexical entry")
    for r in recipients:
        d = by_id[matches[r["world_id"]]]
        if any(
            set(r[k]) & set(d[k]) for k in ("agents", "objects", "locations", "codes")
        ):
            raise ValueError("Donor leakage")
        e, f = [w["variants"]["0"]["events"][0] for w in (r, d)]
        if (e["mover"], e["object"]) != (f["mover"], f["object"]):
            raise ValueError("Changed donor role")
        for w, side in ((r, "recipient"), (d, "donor")):
            if (
                w["split"] != "dev"
                or w["side"] != side
                or not w["world_id"].startswith(f"pictured-dev-{w['seed']}-{side}-")
            ):
                raise ValueError("Out-of-panel world")


def render(w, lang, q, v):
    if w["split"] != "dev" or not w["world_id"].startswith("pictured-dev-"):
        raise ValueError("Development only")
    variant = w["variants"][str(int(v))]
    event = variant["events"][0]
    m, o, d = (event[k] for k in ("mover", "object", "destination"))
    names = [NAMES[lang][k] for k in w["agents"]]
    objects = [ITEMS[lang][k] for k in w["objects"]]
    boxes = [BOXES[lang][k] for k in w["locations"]]
    a, b = w["mention_order"]
    x, y = w["initial"]
    fields = {
        "first": names[a],
        "second": names[b],
        "obj0": objects[0],
        "obj1": objects[1],
        "loc0": boxes[x],
        "loc1": boxes[y],
        "mover": names[m],
        "observer": names[1 - m],
        "object": objects[o],
        "destination": boxes[d],
        "visibility": CUES[lang][int(v)],
        "event_end": "。" if lang == "zh" else ".",
        "agent": names[m if q == "mover" else 1 - m],
        "item": objects[1 - o if q == "unrelated" else o],
    }
    text = ""
    spans = {}
    for literal, key, _, _ in Formatter().parse(
        STORY[lang] + "\n" + QUESTION[lang][int(q == "physical")]
    ):
        text += literal
        if key:
            start = len(text)
            text += fields[key]
            spans[key] = [start, len(text)]
    mapping = dict(zip(w["codes"], w["choice_order"], strict=True))
    text += "\n" + "   ".join(f"{letter}: {boxes[k]}" for letter, k in mapping.items())
    return {
        "world_id": w["world_id"],
        "render_id": f"{w['world_id']}-{lang}-{q}-{int(v)}",
        "language": lang,
        "template": "pictured",
        "text": text,
        "spans": spans,
        "visible": v,
        "query": q,
        "codes": w["codes"],
        "code_to_index": mapping,
        "gold": w["codes"][w["choice_order"].index(variant["answers"][q])],
        "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
    }
