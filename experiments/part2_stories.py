"""Fresh monolingual two-witness, two-color histories for the Part 2 pilot.

Each visibility swap changes both witnesses' answers. The mover, actual
location and stationary object are invariant. All spans are half-open character
offsets relative to the beginning of a story, also valid on prompt prefixes.
"""

import hashlib
from itertools import combinations, product

from experiments.proposal import COLORS, CUES, OBJECTS

SPLITS = ("fit", "localize", "dev")
_LATIN = "Hugo Marie Simon Clara Alex Julie Daniel Rose David Claire Lucas Sophie"
NAMES = {
    "en": _LATIN,
    "fr": _LATIN,
    "zh": "小文 小美 小东 小宁 小华 小兰 小博 小玉 小平 小英 小宇 小敏",
}
STATIONARY = {"en": "the pen", "fr": "le stylo", "zh": "钢笔"}
QUERIES = ("observer", "other", "mover", "physical", "unrelated")


def _prefix(lang, opening, mover, item, dst, stationary):
    a, b, c = opening
    old, new, fixed = (COLORS[lang][i].strip() for i in [1 - dst, dst, stationary])
    if lang == "en":
        return (
            f"{a}, {b} and {c} all know that {item} is in the {old} box and the pen is in the {fixed} box. "
            f"{mover} moves {item} to the {new} box. "
        )
    if lang == "fr":
        return (
            f"{a}, {b} et {c} savent que {item} est dans la boîte {old} et que le stylo est dans la boîte {fixed}. "
            f"{mover} déplace {item} dans la boîte {new}. "
        )
    return (
        f"{a}、{b}和{c}都知道{item}在{old}色盒子里，钢笔在{fixed}色盒子里。"
        f"{mover}把{item}移到了{new}色盒子里。"
    )


def _append_access(text, lang, agents, visible, last):
    gap = "" if lang == "zh" else " "
    end = {"en": " this move.", "fr": " ce déplacement.", "zh": "这次移动。"}[lang]
    start = len(text)
    spans = {}
    for value in (not last, last):
        if value == last:
            text += gap
        label = "target" if value == visible else "other"
        person = agents[0 if value == visible else 1]
        cue = CUES[lang][0][int(value)]
        left = len(text)
        text += person + gap
        if label == "target":
            spans["name"] = (left, left + len(person))
            spans["predicate"] = (len(text), len(text) + len(cue))
        text += cue + end
        spans[label] = (left, len(text))
    spans["clause"] = (start, len(text))
    return text, spans


def episodes(split):
    """96 worlds × 3 languages × 2 sentence orders × 2 assignments."""
    start = 4 * SPLITS.index(split)
    draws = product(range(4), range(3), range(4), range(2))
    triples = list(combinations(range(start, start + 4), 3))
    for i, (group, m, obj, dst) in enumerate(draws):
        wid = f"p2-swap-{split}-{i:03d}"
        # Opposite rotations independently balance actor identities and roles.
        step = 1 if (group + obj) % 2 else -1
        direction = 1 if (group // 2 + obj) % 2 else -1
        stationary = (group + obj // 2) % 2
        for lang, names in NAMES.items():
            triple = [names.split()[idx] for idx in triples[group]]
            agents = [triple[idx % 3] for idx in (m + step, m - step, m)]
            opening = [triple[(2 * m + obj + direction * j) % 3] for j in range(3)]
            head = _prefix(
                lang, opening, agents[2], OBJECTS[lang][obj], dst, stationary
            )
            for last, visible in product([False, True], repeat=2):
                text, spans = _append_access(head, lang, agents, visible, last)
                rid = f"{wid}-{lang}-{int(last)}-{int(visible)}"
                yield {
                    "world_id": wid,
                    "language": lang,
                    "split": split,
                    "template": "swap",
                    "agents": agents,
                    "opening": opening,
                    "object": obj,
                    "physical": dst,
                    "mover": dst,
                    "observer": dst if visible else 1 - dst,
                    "other": 1 - dst if visible else dst,
                    "unrelated": stationary,
                    "visible": visible,
                    "last": last,
                    "text": text,
                    "spans": spans,
                    "render_id": rid,
                    "story_id": rid,
                }


def prompts(stories):
    for r in stories:
        lang = r["language"]
        for q in QUERIES:
            item = STATIONARY[lang] if q == "unrelated" else OBJECTS[lang][r["object"]]
            person = r["agents"][{"observer": 0, "other": 1, "mover": 2}.get(q, 0)]
            fact = q == "physical"
            if lang == "en":
                query = (
                    f" {item.capitalize()} is now in the"
                    if fact
                    else f" {person} thinks {item} is in the"
                )
            elif lang == "fr":
                query = (
                    f" {item.capitalize()} est maintenant dans la boîte"
                    if fact
                    else f" {person} pense que {item} est dans la boîte"
                )
            else:
                query = f"{item}现在在" if fact else f"{person}认为{item}在"
            text = r["text"] + query
            yield {
                **r,
                "story": r["text"],
                "text": text,
                "codes": COLORS[lang],
                "gold": COLORS[lang][r[q]],
                "query": q,
                "render_id": r["render_id"] + "-" + q,
                "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
            }
