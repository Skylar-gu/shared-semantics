"""Audit the archived belief pilot without importing or executing its scripts."""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path


def audit(folder):
    archive = {}
    hashes = {}
    for filename in ("pilot.json", "pilot2.json"):
        raw = (folder / filename).read_bytes()
        hashes[filename] = sha256(raw).hexdigest()
        rows = json.loads(raw)
        archive[filename] = rows
    # The second run records the histories for both runs. Join by world,
    # verifying that box orders, initial states, outcomes and labels agree.
    worlds = {}
    for x in archive["pilot2.json"]:
        key = x["k"], x["i"], x["vis"]
        attributes = x["init"], x["mv"], x["boxes"]
        if worlds.setdefault(key, attributes) != attributes:
            raise ValueError(f"Inconsistent world {key}")
    groups = defaultdict(dict)
    for filename, rows in archive.items():
        for x in rows:
            k, i, v, lang = x["k"], x["i"], x["vis"], x["l"]
            condition = x.get("var", "after")
            if filename == "pilot.json" and lang == "zh":
                condition = "bare_colour"
            init, moves, boxes = worlds[k, i, v]
            if len(moves) != k or moves[-1][-1] != v or boxes != x["boxes"]:
                raise ValueError(f"History mismatch {x}")
            observer = 1 - moves[-1][0]
            physical = moves[-1][1]
            # Reverse lookup supplies an independent oracle for this single-object task.
            belief = next(
                (d for mover, d, seen in reversed(moves) if mover == observer or seen),
                init,
            )
            gold = {"observer": belief, "mover": physical, "W": physical}[x["role"]]
            if (
                x["gold"] != gold
                or x["W"] != physical
                or x["pred"] not in boxes
                or x["ok"] != (x["pred"] == gold)
            ):
                raise ValueError(f"Label mismatch {x}")
            group = groups[k, condition, lang]
            key = i, v, x["role"]
            if key in group:
                raise ValueError(f"Duplicate row {key}")
            group[key] = x
    if len(groups) != 14:
        raise ValueError("Missing or unexpected conditions")

    counts = {}
    for (k, condition, lang), group in sorted(groups.items()):
        if len(group) != 96 * 2 * 3:
            raise ValueError("Unexpected number of queries")
        pairs = []
        switched = []
        for i in range(96):
            a, b = (group[i, v, "observer"] for v in [0, 1])
            initial, history, boxes = worlds[k, i, 1]
            other = worlds[k, i, 0]
            if other != (initial, history[:-1] + [[*history[-1][:2], 0]], boxes):
                raise ValueError(f"Not a minimal pair {i}")
            if condition == "bare_colour":
                for v in (0, 1):
                    for role in ("observer", "mover", "W"):
                        key = i, v, role
                        if group[key]["p"] != groups[k, "after", lang][key]["p"]:
                            raise ValueError("Chinese prompts differ")
            if k == 2 and history[0][0] != history[1][0]:
                switched.append((b["ok"], b["pred"] == history[0][1]))
            pairs.append((a, b))
        changed = [(a, b) for a, b in pairs if a["gold"] != b["gold"]]
        counts[f"{k}_{condition}_{lang}"] = {
            "all": len(pairs),
            "correct": sum(a["ok"] and b["ok"] for a, b in pairs),
            "changed": len(changed),
            "changed_correct": sum(a["ok"] and b["ok"] for a, b in changed),
            "physical_correct": sum(
                x["ok"] for x in group.values() if x["role"] == "W"
            ),
            "observer_correct": sum(a["ok"] + b["ok"] for a, b in pairs),
            "seen_gave_unseen_gold": sum(b["pred"] == a["gold"] for a, b in changed),
            "switch_seen": len(switched),
            "switch_seen_correct": sum(ok for ok, _ in switched),
            "switch_seen_first_destination": sum(prev for _, prev in switched),
        }
    return {"sha256": hashes, "counts": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Directory holding pilot.json and pilot2.json"
    )
    print(json.dumps(audit(parser.parse_args().archive), indent=2))
