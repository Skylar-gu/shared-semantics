"""Rescore box controls in physical locations, independently of option order."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

FORMS = ("base", "letters", "order", "facts", "empty_first", "empty_last")
KEY = ["parent", "shared", "visible"]
DRAWS = np.random.default_rng(93).multinomial(48, [1 / 48] * 48, 5000)


def decode(row, lookup, expected):
    logits = np.asarray(row["logits"])
    codes = row["codes"]
    if (
        len(codes) != 3
        or not np.isfinite(logits).all()
        or set(lookup.values()) != {0, 1, 2}
        or lookup[row["gold"]] != expected
    ):
        raise ValueError("Invalid answer")
    loc = lookup[codes[int(logits.argmax())]]
    if loc != lookup[row["pred"]]:
        raise ValueError("Incorrect stored answer")
    tie = int((logits == logits.max()).sum()) != 1
    return loc, tie


def read(folder):
    def load(name):
        return json.loads((folder / (name + ".json")).read_text())

    if not load("status")["complete"]:
        raise ValueError("Incomplete run")
    worlds, _, prompts = load("panel")
    maps = {r["render_id"]: r["code_to_index"] for r in prompts}
    trials = {}
    for arm in ("clean", "fixed"):
        table = load(arm)
        trials[arm] = {(r["world_id"], r["visible"], r["query"]): r for r in table}
        if len(trials[arm]) != len(table) or len(table) != 2304:
            raise ValueError("Incomplete responses")
    cases = []
    for w in worlds:
        e = w["variants"]["0"]["events"][0]
        origin = w["initial"][e["object"]]
        other = w["initial"][1 - e["object"]]
        destination = e["destination"]
        for v in (False, True):
            target = destination if v else origin
            wanted = origin if v else destination
            r = {
                "parent": int(w["parent"][-3:]),
                "form": w["form"],
                "shared": destination == other,
                "visible": v,
                "origin": origin,
                "other": other,
                "destination": destination,
            }
            for arm, q in product(trials, ("observer", "unrelated")):
                s = trials[arm][w["world_id"], v, q]
                loc, tie = decode(
                    s, maps[s["render_id"]], target if q == "observer" else other
                )
                col = arm if q == "unrelated" else arm + "_target"
                r[col] = loc
                r[col + "_tie"] = tie
                expected = (
                    other
                    if q == "unrelated"
                    else (target if arm == "clean" else wanted)
                )
                r[col + "_correct"] = loc == expected and not tie
            cases.append(r)
    data = pd.DataFrame(cases).sort_values(["form", *KEY]).reset_index(drop=True)
    if len(data) != 1152 or data.duplicated(["form", *KEY]).any():
        raise ValueError("Wrong cases")
    data["changed"] = data.clean != data.fixed
    data["loss"] = data.clean_correct & ~data.fixed_correct
    data["repair"] = ~data.clean_correct & data.fixed_correct
    data["natural"] = data.clean != data.groupby(
        ["parent", "form", "shared"]
    ).clean.transform("first")
    data["stable_correct"] = data.clean_correct & data.fixed_correct
    return data


def limits(delta):
    samples = DRAWS @ delta.mean(axis=1) / 48
    return np.quantile(samples, [0.025, 0.975])


def summarize(data, language):
    base = data[data.form == "base"].set_index(KEY).sort_index()
    totals = []
    effects = []
    for form in FORMS:
        frame = data[data.form == form].set_index(KEY).sort_index()
        for col in ("origin", "other", "destination"):
            if not frame[col].equals(base[col]):
                raise ValueError("World alignment failed")
        for shared in (False, True):
            g = frame.xs(shared, level="shared")
            ref = base.xs(shared, level="shared")
            exact = (ref.clean == g.clean) & (ref.fixed == g.fixed)
            pairs = g.clean_target_correct.to_numpy().reshape(48, 2).all(1)
            totals.append(
                {
                    "language": language,
                    "form": form,
                    "shared": shared,
                    "attempts": len(g),
                    "changed": g.changed.sum(),
                    "loss": g.loss.sum(),
                    "repair": g.repair.sum(),
                    "before": g.clean_correct.sum(),
                    "after": g.fixed_correct.sum(),
                    "clean_ties": g.clean_tie.sum(),
                    "fixed_ties": g.fixed_tie.sum(),
                    "original_changed": ref.changed.sum(),
                    "both": (ref.changed & g.changed).sum(),
                    "same_transition": (ref.changed & exact).sum(),
                    "same_unedited": (g.clean == ref.clean).sum(),
                    "same_edited": (g.fixed == ref.fixed).sum(),
                    "natural_pairs": g.natural.sum(),
                    "lost_to_origin": (g.loss & (g.fixed == g.origin)).sum(),
                    "clean_target_pairs": pairs.sum(),
                    "eligible": g.clean_target_correct.sum(),
                    "intended": (g.clean_target_correct & g.fixed_target_correct).sum(),
                    "all_intended": g.fixed_target_correct.sum(),
                }
            )
        for metric in ("changed", "natural", "loss", "clean_correct"):

            def gap(x, key=metric):
                vals = x[key].to_numpy(dtype=float).reshape(48, 2, 2)
                if key == "natural":
                    vals = vals[:, :, 1:]
                return vals[:, 1] - vals[:, 0]

            direct = gap(frame)
            reduction = direct - gap(base)
            low, high = limits(direct)
            a, b = limits(reduction)
            effects.append(
                {
                    "language": language,
                    "form": form,
                    "metric": metric,
                    "occupied_minus_empty": direct.mean(),
                    "low": low,
                    "high": high,
                    "difference_from_base": reduction.mean(),
                    "difference_low": a,
                    "difference_high": b,
                }
            )
    return pd.DataFrame(totals), pd.DataFrame(effects)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    outputs = []
    all_cases = []
    for lang in ("en", "fr", "zh"):
        frame = read(args.run / lang)
        outputs.append(summarize(frame, lang))
        all_cases.append(frame.assign(language=lang))
    args.out.mkdir(exist_ok=False, parents=True)
    for k, name in enumerate(("summary", "effects")):
        table = pd.concat([item[k] for item in outputs], ignore_index=True)
        table.to_csv(args.out / (name + ".csv"), index=False)
        if k == 0:
            print(
                table.pivot(
                    index=["language", "form"],
                    columns="shared",
                    values=["changed", "natural_pairs", "same_transition"],
                ).to_string()
            )
    pd.concat(all_cases, ignore_index=True).to_csv(args.out / "cases.csv", index=False)


if __name__ == "__main__":
    main()
