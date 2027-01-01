"""Paired, deterministic histories. World IDs group all final-visibility variants."""

import random
from itertools import permutations

from .world import answers, replay

LANGUAGES = ("en", "fr", "zh")
TEMPLATES = ("explicit", "paraphrase")
QUERIES = (
    "observer",
    "mover",
    "physical",
    "visibility",
    "object",
    "actor",
    "role",
    "unrelated",
)


def worlds(seed, split="pilot", count=96, moves=1):
    if (
        split not in ("pilot", "fit", "dev", "test", "ood")
        or count % 2
        or count <= 0
        or moves not in range(1, 5)
    ):
        raise ValueError("expected a known split, an even world count and 1–4 moves")
    rng = random.Random(f"{seed}/{split}/{moves}")
    records = []
    orders = list(permutations(range(3)))
    unique = {}
    schedules = {}
    if split == "pilot" and count > 96:
        raise ValueError("pilot limited to 96 worlds")
    for i in range(count // 2):
        m, obj = i % 2, i // 2 % 2
        if i % 6 == 0:
            rng.shuffle(orders)
        # Match roles across the pair, vary lexical payload and choice mapping.
        for side in range(2):
            group = (i // 4 + side) % 2

            def identities(n, group=group):
                base = n * (group + 2 * (split == "ood"))
                return list(range(base, base + n))

            code_set = (i // 8 + side) % 2
            initial = rng.sample(range(3), 2)
            events = []
            loc = initial.copy()
            for t in range(moves):
                actor, target = (
                    (m, obj) if t == moves - 1 else (rng.randrange(2), rng.randrange(2))
                )
                dest = rng.choice([d for d in range(3) if d != loc[target]])
                events.append(
                    {
                        "mover": actor,
                        "object": target,
                        "destination": dest,
                        "visible": bool(rng.randrange(2)),
                    }
                )
                loc[target] = dest
            order = list(orders[(i + 3 * side) % 6])
            if split == "pilot" and moves == 1:
                key = (group, m, obj)
                if key not in unique:
                    unique[key] = [
                        (list(init), d)
                        for init in permutations(range(3), 2)
                        for d in range(3)
                        if d != init[obj]
                    ]
                    rng.shuffle(unique[key])
                initial, events[-1]["destination"] = unique[key].pop()
                # Balance the six possible pairs of (unseen, seen) answer letters.
                key = (group, m, obj, code_set)
                if key not in schedules:
                    schedules[key] = orders.copy()
                    rng.shuffle(schedules[key])
                answer_positions = schedules[key].pop()
                d = events[-1]["destination"]
                for slot, location in zip(
                    answer_positions,
                    (initial[obj], d, 3 - initial[obj] - d),
                    strict=True,
                ):
                    order[slot] = location
            variants = {}
            for vis in (False, True):
                seq = events[:-1] + [dict(events[-1], visible=vis)]
                history = replay(initial, seq)
                variants[str(int(vis))] = {
                    "events": seq,
                    "states": history,
                    "answers": answers(history, seq),
                }
            wid = f"{split}-{seed}-{moves}-{2 * i + side:04d}"
            records.append(
                {
                    "world_id": wid,
                    "split": split,
                    "seed": seed,
                    "agents": identities(2),
                    "objects": identities(2),
                    "locations": identities(3),
                    "initial": initial,
                    "variants": variants,
                    "mention_order": [1, 0] if (i // 2 + side) % 2 else [0, 1],
                    "codes": list(("ABC", "DEF")[code_set]),
                    "choice_order": order,
                }
            )
    return records


def donors(seed, **kwargs):
    records = worlds(seed, **kwargs)
    return {w["world_id"]: records[i ^ 1]["world_id"] for i, w in enumerate(records)}


def pilot(seed):
    from .render import render

    return [
        render(w, language, template, query, visible)
        for w in worlds(seed)
        for language in LANGUAGES
        for template in TEMPLATES
        for visible in (False, True)
        for query in QUERIES
    ]
