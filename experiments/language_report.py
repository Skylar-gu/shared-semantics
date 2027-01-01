"""Recompute paired layout contrasts and audit local evaluation records."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from shared_computation import external
from shared_computation.cli import digest
from shared_computation.language_screen import summarize


def read(folder, kind, pattern="*.json"):
    return [
        r
        for f in sorted((folder / kind).glob(pattern))
        for r in json.loads(f.read_text())
    ]


def contrast(frame, column, keys, value="correct"):
    """True minus false with all repetitions of a base layout resampled together."""
    wide = frame.pivot(index=["layout_pair", *keys], columns=column, values=value)
    if set(wide.columns) != {False, True} or wide.isna().any().any():
        raise ValueError("Incomplete contrast")
    delta = wide[True].astype(float) - wide[False].astype(float)
    clusters = delta.groupby(level="layout_pair")
    if clusters.size().nunique() != 1:
        raise ValueError("Unbalanced layout counts")
    means = clusters.mean().to_numpy()
    draws = np.random.default_rng(30).choice(means, (10000, len(means))).mean(axis=1)
    return {
        "n": len(delta),
        "clusters": len(means),
        "off": int(wide[False].sum()),
        "on": int(wide[True].sum()),
        "gains": int((delta > 0).sum()),
        "losses": int((delta < 0).sum()),
        "gap": float(delta.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def layouts(rows):
    frame = pd.DataFrame(rows)
    ids = ["layout_pair", "together", "event_index", "other_visible"]
    pairs = frame.pivot(index=["template", *ids], columns="visible", values="correct")
    if pairs.isna().any().any() or pairs.shape != (960, 2):
        raise ValueError("Incomplete layout panel")
    paired = pairs.all(axis=1).rename("both").reset_index()
    out = {}
    for name, g in frame.groupby("template"):
        data = paired[paired.template == name]
        missed = g[~g.visible]
        result = {}
        for event, sub in data.groupby("event_index"):
            result[str(event)] = {
                "pairs": len(sub),
                "both": int(sub.both.sum()),
                "apart": int(sub.loc[~sub.together, "both"].sum()),
                "together": int(sub.loc[sub.together, "both"].sum()),
                "missed_other_visible": contrast(
                    missed[missed.event_index == event], "other_visible", ["together"]
                ),
            }
        joined = g.pivot(index=ids, columns="visible", values=["gold", "pred"])
        errors = joined[("pred", False)] != joined[("gold", False)]
        result["missed_errors"] = int(errors.sum())
        result["missed_chose_current"] = int(
            (joined[("pred", False)] == joined[("gold", True)]).sum()
        )
        result["missed_other_visible"] = contrast(
            missed, "other_visible", ["together", "event_index"]
        )
        result["seen_other_visible"] = contrast(
            g[g.visible], "other_visible", ["together", "event_index"]
        )
        result["missed_together"] = contrast(
            missed, "together", ["other_visible", "event_index"]
        )
        result["missed_together_fixed_target"] = contrast(
            missed[missed.event_index != missed.changed_event],
            "together",
            ["other_visible", "event_index"],
        )
        if name != "equal":
            cmp = paired[paired.template.isin(["equal", name])].copy()
            cmp["active"] = cmp.template == name
            result["both_vs_equal"] = contrast(cmp, "active", ids[1:], "both")
        out[name] = result
    return out


def benchmark(rows):
    items = {r["render_id"]: r for r in external.tom()}
    if set(items) != {r["render_id"] for r in rows}:
        raise ValueError("ToMBench coverage")
    answers = {}
    for r in rows:
        source = items[r["render_id"]]
        if (
            source["prompt_checksum"] != r["prompt_checksum"]
            or r["gold"] != source["gold"]
        ):
            raise ValueError("ToMBench source mismatch")
        options = [
            line[3:].strip().lower() for line in source["text"].splitlines()[-4:]
        ]
        key = r["language"], r["world_id"], r["query"]
        answers[key] = [options[r["codes"].index(x)] for x in [r["pred"], r["gold"]]]
    report = {}
    for lang in ["zh", "en"]:
        counts = Counter()
        for i in range(50):
            w = f"False Belief Task-{i}"
            current = answers[lang, w, "current"][1]
            initial = answers[lang, w, "initial"][1]
            first = answers[lang, w, "search_1"]
            second = answers[lang, w, "search_2"]
            mismatch = first[1] != current or second[1] != initial or initial == current
            counts["inconsistent_location_strings"] += int(mismatch)
            counts["both"] += int(first[0] == first[1] and second[0] == second[1])
            if lang == "zh":
                if mismatch:
                    raise ValueError("Unexpected Chinese search labels")
                counts["mover_chose_initial"] += int(first[0] == initial)
                counts["mover_other"] += int(first[0] not in [initial, current])
        report[lang] = dict(counts)
    return report


def patch_counts(folder):
    out = {}
    for arm in ["whole", "whole_noise", "post", "post_noise"]:
        rows = read(folder, "patch", arm + "_[0-9]*.json")
        targets = [r for r in rows if r["gold"] != r["cf_gold"]]
        eligible = [r for r in targets if r["donor_ok"] and r["gold"] == r["clean"]]
        control = [r for r in rows if r["query"] == "unrelated"]
        if len(rows) != 448 or len(targets) != 112 or len(control) != 112:
            raise ValueError("Unexpected intervention size")
        out[arm] = {
            "hits": sum(r["pred"] == r["cf_gold"] for r in targets),
            "eligible": len(eligible),
            "eligible_hits": sum(r["pred"] == r["cf_gold"] for r in eligible),
            "spoiled": sum(r["pred"] != r["gold"] == r["clean"] for r in control),
            "fixed": sum(r["clean"] != r["gold"] == r["pred"] for r in control),
            "changed": sum(r["pred"] != r["clean"] for r in control),
        }
    return out


def audit(folder, output, kinds):
    status = json.loads((folder / "status.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    if digest(manifest) != status["manifest"]:
        raise ValueError("Run manifest mismatch")
    for kind in kinds:
        rows = read(folder, kind)
        if len(rows) != status[kind]["prompts"] or len(
            {r["render_id"] for r in rows}
        ) != len(rows):
            raise ValueError("Missing or repeated predictions")
        for r in rows:
            expected = r["codes"][np.argmax(r["logits"])]
            if r["pred"] != expected or r["correct"] != (expected == r["gold"]):
                raise ValueError("Score mismatch")
        table = summarize(rows)
        pd.testing.assert_frame_equal(table, pd.read_csv(folder / f"{kind}.csv"))
        table.to_csv(output / f"{kind}.csv", index=False)
    return status["manifest"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("formats", type=Path)
    parser.add_argument("reminders", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    external.files()
    result = {
        "base_manifest": audit(
            a.run, a.out, ["single", "two", "tom", "africa", "reading"]
        ),
        "format_manifest": audit(a.formats, a.out, ["format"]),
        "reminder_manifest": audit(a.reminders, a.out, ["reminders"]),
        "paired": layouts(read(a.run, "two")),
        "tom": benchmark(read(a.run, "tom")),
        "patch": patch_counts(a.run),
    }
    access = [
        r
        for r in read(a.run, "single")
        if r["query"] == "visibility" and r["template"] == "equal"
    ]
    result["access_choices"] = {
        str(v): dict(
            Counter(
                ["seen", "missed", "uncertain"][r["code_to_index"][r["pred"]]]
                for r in access
                if r["visible"] == v
            )
        )
        for v in (False, True)
    }
    original = [dict(r, template="".join(r["codes"])) for r in read(a.run, "africa")]
    summarize(original).to_csv(a.out / "original_codes.csv", index=False)
    fmt = pd.DataFrame(read(a.formats, "format"))
    group = fmt[fmt.language != "zh"]
    pairs = group.pivot(
        index=["language", "query", "world_id", "template"],
        columns="visible",
        values="correct",
    )
    cross = pairs.all(axis=1).unstack("template")
    if pairs.isna().any().any() or cross.isna().any().any() or cross.shape != (576, 3):
        raise ValueError("Unmatched format comparison")
    result["paired_codes"] = {
        f"{lang}_{q}": {
            "only_ABC": int((g.ABC & ~g.DEF).sum()),
            "only_DEF": int((~g.ABC & g.DEF).sum()),
            "both": int((g.ABC & g.DEF).sum()),
        }
        for (lang, q), g in cross.groupby(level=["language", "query"])
    }
    reminders = read(a.reminders, "reminders")
    comparison = pd.DataFrame(
        [
            dict(r, template="base")
            for r in original
            if r["query"] in ("observer", "physical")
        ]
        + [r for r in reminders if r["language"] != "zh"]
        + group[group.template == "extra_en"].to_dict(orient="records")
    )
    keys = ["language", "query", "world_id"]
    if (comparison.groupby(keys + ["visible"]).gold.nunique() != 1).any():
        raise ValueError("Answer changed with reminder")
    matched = comparison.pivot(
        index=[*keys, "template"], columns="visible", values="correct"
    )
    by_arm = matched.all(axis=1).unstack("template")
    if (
        matched.isna().any().any()
        or by_arm.isna().any().any()
        or by_arm.shape != (576, 3)
    ):
        raise ValueError("Missing reminder arm")
    result["reminders"] = {
        f"{lang}_{q}": {
            arm: {
                "both": int(g[arm].sum()),
                "gains_vs_base": int((g[arm] & ~g.base).sum()),
                "losses_vs_base": int((~g[arm] & g.base).sum()),
            }
            for arm in ("base", "repeat", "extra_en")
        }
        for (lang, q), g in by_arm.groupby(level=["language", "query"])
    }
    access_by_hash = {r["prompt_checksum"]: r["pred"] for r in access}
    result["repeated_visibility_disagreements"] = {}
    for name, panel in [
        ("format", fmt[fmt.template == "ma-formal-base"].to_dict(orient="records")),
        ("reminders", [r for r in reminders if r["template"] == "dao-last"]),
    ]:
        if set(access_by_hash) != {r["prompt_checksum"] for r in panel}:
            raise ValueError("Unmatched repeats")
        result["repeated_visibility_disagreements"][name] = sum(
            access_by_hash[r["prompt_checksum"]] != r["pred"] for r in panel
        )
    (a.out / "effects.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (a.out / "patch.json").write_text((a.run / "patch.json").read_text() + "\n")


if __name__ == "__main__":
    main()
