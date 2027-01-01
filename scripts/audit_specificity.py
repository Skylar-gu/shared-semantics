"""Audit within-language development controls directly from the archived shards."""

import argparse
import json
from pathlib import Path

import pandas as pd


def load(folder):
    prompts = {
        p["render_id"]: p for p in json.loads((folder / "dev_prompts.json").read_text())
    }
    worlds = {
        w["world_id"]: w for w in json.loads((folder / "dev_worlds.json").read_text())
    }
    if not all(w["split"] == "dev" for w in worlds.values()):
        raise ValueError("This audit only uses development worlds")
    for lang in ("en", "fr", "zh"):
        shards = folder / lang / "contrasts"
        methods = {}
        for arm in ("clause", "identity", "clause_random", "reverse"):
            raw = [
                r
                for f in shards.glob(f"{arm}_[0-9]*.json")
                for r in json.loads(f.read_text())
            ]
            methods[arm] = {(r["world_id"], r["visible"], r["query"]): r for r in raw}
            if len(raw) != len(methods[arm]) or len(raw) != 8 * len(worlds):
                raise ValueError("Incomplete or duplicated development rows")
        for (wid, v, q), row in methods["clause"].items():
            prompt = prompts[row["render_id"]]
            w = worlds[wid]
            (event,) = w["variants"]["0"]["events"]
            m, o = event["mover"], event["object"]
            orig = w["initial"][o]
            other = w["initial"][1 - o]
            dest = event["destination"]
            moved_target = orig if v else dest
            pred, base, gold = [
                prompt["code_to_index"][row[k]] for k in ("pred", "clean", "gold")
            ]
            alternate = methods["identity"][wid, not v, q]
            if (
                prompt["code_to_index"]
                != prompts[alternate["render_id"]]["code_to_index"]
            ):
                raise ValueError("Answer mapping changed across visibility")
            natural = prompt["code_to_index"][alternate["pred"]]
            for arm, records in methods.items():
                sample = records[wid, v, q]
                if (
                    sample["clean"] != row["clean"]
                    or sample["gold"] != row["gold"]
                    or sample["render_id"] != row["render_id"]
                ):
                    raise ValueError("Unmatched clean predictions")
                if arm == "identity" and sample["pred"] != row["clean"]:
                    raise ValueError("Identity patch drifted")
            if (
                prompt["language"] != lang
                or alternate["gold"] != row["cf_gold"]
                or (
                    q == "unrelated"
                    and (
                        prompt["query_agent"] != 1 - m
                        or prompt["query_object"] != 1 - o
                        or gold != other
                    )
                )
            ):
                raise ValueError("Query role, label or language mismatch")
            yield {
                "lang": lang,
                "wid": wid,
                "visible": v,
                "q": q,
                "mover": m,
                "obj": o,
                "mention": w["mention_order"].index(m),
                "old": orig,
                "dest": dest,
                "other": other,
                "coincidence": dest == other,
                "conflict": moved_target != other,
                "aid": w["agents"][1 - m],
                "oid": w["objects"][1 - o],
                "base": base,
                "pred": pred,
                "gold": gold,
                "natural": natural,
                "hit": pred == moved_target,
                "clean": base == gold,
                "correct": pred == gold,
                "flip": pred != base,
                "damage": base == gold and pred != gold,
                "repair": base != gold and pred == gold,
                "preexisting": base != natural,
                "reproduced": pred == natural,
                "patch_only": base == natural and pred != base,
                "noise": methods["clause_random"][wid, v, q]["pred"] != row["clean"],
                "reverse": methods["reverse"][wid, v, q]["pred"] != row["clean"],
                "letter": row["gold"],
                "first": prompt["codes"].index(row["gold"]) == 0,
                "donor": row["donor_ok"],
            }


def summarize(frame):
    # All rows are directions, not independent samples. Keep both directions.
    data = frame[frame.q == "unrelated"].copy()
    data["both_clean"] = data.clean & ~data.preexisting
    data["old_error"] = data.damage & (data.pred == data.old)
    data["target_error"] = data.damage & data.hit
    data["matches_natural"] = data.flip & data.reproduced
    data["n"] = 1

    def tally(x, *keys):
        return (
            x.groupby(["lang", *keys])[
                [
                    "n",
                    "clean",
                    "flip",
                    "damage",
                    "repair",
                    "preexisting",
                    "matches_natural",
                    "old_error",
                    "target_error",
                    "noise",
                    "reverse",
                ]
            ]
            .sum()
            .to_string()
        )

    print("Predictions changed by query")
    print(frame.groupby(["lang", "q"]).flip.agg(["sum", "size"]).to_string())
    print("Stationary-object controls, all")
    print(tally(data))
    print("Both visibility prompts originally correct")
    print(tally(data[data.both_clean]))
    print("Regressions on those stable prompts")
    print(
        data[data.both_clean & data.flip][
            ["lang", "wid", "visible", "base", "pred"]
        ].to_string(index=False)
    )
    for keys in [
        ("coincidence", "visible"),
        ("mover", "coincidence"),
        ("aid",),
        ("mention",),
        ("first",),
    ]:
        print(tally(data, *keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/within"))
    summarize(pd.DataFrame(load(parser.parse_args().folder)))
