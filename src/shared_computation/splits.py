"""Prespecified main study draws. No model calls.

Use build_split(seed, "fit") for training data and build(seed) only for the
manifest. In generate.py, worlds(seed) defines the separate pilot, and varying
its split argument only resamples exploratory worlds. It does not partition
the vocabulary or protect against held-out combinations.
"""

import json
import random
from hashlib import sha256
from itertools import combinations, permutations

from .world import answers, replay

COUNTS = {"fit": 1000, "dev": 200, "test": 500, "ood": 300}


def _lexical_pairs(split):
    # Assign all renderings of an agent/object combination to one split,
    # including code permutations, interventions and new random seeds.
    pairs = []
    for agents in combinations(range(4), 2):
        for objects in combinations(range(4), 2):
            left = (agents, objects)
            right = tuple(tuple(i for i in range(4) if i not in s) for s in left)
            if left < right and left != ((0, 1), (0, 1)):  # both pilot banks
                pairs.append((left, right))
    random.Random("lexical-partition-v1").shuffle(pairs)
    if split == "ood":
        return [
            tuple(tuple(tuple(i + 4 for i in s) for s in side) for side in p)
            for p in pairs
        ]
    return {"fit": pairs[:10], "dev": pairs[10:12], "test": pairs[12:]}[split]


def _paired_locations(x, y, rng, offset):
    # A permutation of ordered initial color pairs that never shares a color.
    shift = 1 if (x - y) % 6 == 3 else 3
    first = [x, y]
    second = [(a + shift) % 6 for a in first]
    remaining = sorted(set(range(6)) - set(first + second))
    rng.shuffle(remaining)
    for initial, extra in zip((first, second), remaining, strict=True):
        colors = sorted([*initial, extra])
        yield [a + offset for a in colors], [colors.index(a) for a in initial]


def _record(wid, split, seed, identities, locations, roles, codes, rng):
    colors, initial = locations
    current = initial.copy()
    events = []
    for mover, obj, seen in roles:
        dst = rng.choice([i for i in range(3) if i != current[obj]])
        events.append(
            {"mover": mover, "object": obj, "visible": seen, "destination": dst}
        )
        current[obj] = dst
    variants = {}
    for value in (False, True):
        seq = [dict(e) for e in events]
        seq[-1]["visible"] = value
        history = replay(initial, seq)
        variants[str(int(value))] = {
            "events": seq,
            "states": history,
            "answers": answers(history, seq),
        }
    agents, objects = identities
    return {
        "world_id": wid,
        "split": split,
        "seed": seed,
        "agents": list(agents),
        "objects": list(objects),
        "locations": colors,
        "initial": initial,
        "variants": variants,
        "mention_order": rng.sample(range(2), 2),
        "codes": list(codes),
        "choice_order": rng.sample(range(3), 3),
    }


def build_split(seed, split):
    """Balanced lengths within one pair where feasible. Never reads other split records."""
    rng = random.Random(f"main-v1/{seed}/{split}")
    pools = [
        (p, x, y) for p in _lexical_pairs(split) for x, y in permutations(range(6), 2)
    ]
    rng.shuffle(pools)
    data = []
    for pair_index in range(COUNTS[split] // 2):
        (left, right), x, y = pools[pair_index % len(pools)]
        m, o = (pair_index + pair_index // len(pools)) % 2, pair_index // 2 % 2
        n = 2 + pair_index // 4 % 3 if split == "ood" else 1 + pair_index // 4 % 4
        roles = [
            (rng.randrange(2), rng.randrange(2), bool(rng.randrange(2)))
            for _ in range(n - 1)
        ]
        # Hold out a handoff: different movers manipulate the same object on
        # the final two turns. Distinguishes own-action bias from recency.
        if split == "ood":
            roles[-1] = (1 - m, o, bool(rng.randrange(2)))
        elif roles and roles[-1][:2] == (1 - m, o):
            roles[-1] = (1 - m, 1 - o, roles[-1][2])
        roles.append((m, o, False))
        locations = _paired_locations(x, y, rng, 6 if split == "ood" else 0)
        code_sets = rng.sample(["ABC", "DEF"], 2)
        for side, loc in enumerate(locations):
            wid = f"{split}-{seed}-{n}-{2 * pair_index + side:04d}"
            identity = (left, right)[side]
            # Keep each lexical side matched to its own permutation of colors.
            data.append(
                _record(wid, split, seed, identity, loc, roles, code_sets[side], rng)
            )
    return data


def build(seed):
    return {s: build_split(seed, s) for s in COUNTS}


def manifest(data):
    ids = {split: [w["world_id"] for w in records] for split, records in data.items()}
    checksum = sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {"ids": ids, "sha256": checksum}


def visibility_pairs(records, source, target, query="observer", template="explicit"):
    """Match opposite lexical banks before inspecting any model response."""
    from .render import render

    if len(records) % 2:
        raise ValueError("unpaired world")
    for i, w in enumerate(records):
        donor = records[i ^ 1]
        if w["split"] != donor["split"] or any(
            set(w[k]) & set(donor[k])
            for k in ("agents", "objects", "locations", "codes")
        ):
            raise ValueError("invalid donor")
        events = w["variants"]["0"]["events"]
        other = donor["variants"]["0"]["events"]
        if [(e["mover"], e["object"]) for e in events] != [
            (e["mover"], e["object"]) for e in other
        ]:
            raise ValueError("mismatched roles")
        for before in (False, True):
            base, cf = [
                render(w, target, template, query, v) for v in (before, not before)
            ]
            d0, d1 = [
                render(donor, source, template, query, v) for v in (before, not before)
            ]
            unaffected = [
                render(w, target, template, q, before)["render_id"]
                for q in ("mover", "physical", "unrelated", "object", "actor", "role")
            ]
            yield {
                "pair_id": f"{base['render_id']}__{d0['render_id']}",
                "recipient_world": w["world_id"],
                "donor_world": donor["world_id"],
                "recipient_base": base["render_id"],
                "recipient_cf": cf["render_id"],
                "donor_base": d0["render_id"],
                "donor_cf": d1["render_id"],
                "target_variable": "visibility",
                "role": "observer",
                "event_index": len(events),
                "from_value": before,
                "to_value": not before,
                "clean": base["gold"],
                "patched": cf["gold"],
                "changed": base["gold"] != cf["gold"],
                "unaffected": unaffected,
                "source": source,
                "target": target,
                "split": w["split"],
                "moves": len(events),
            }
