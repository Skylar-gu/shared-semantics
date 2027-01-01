"""Audit Qwen ablations independently of the intervention implementation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LANGS = ("en", "fr", "zh")
ARMS = (
    "clean",
    "erase",
    "erase_random",
    "erase_restore",
    "shuffle",
    "shuffle_random",
    "shuffle_restore",
)
CONTROLS = ("physical", "mover", "unrelated")
QUERIES = ("observer", *CONTROLS, "visibility", "preference")


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def strict(row):
    x = np.asarray(row.logits)
    codes = list(row.codes)
    if x.shape != (3,) or not np.isfinite(x).all() or row.pred != codes[x.argmax()]:
        raise ValueError("Invalid answer scores")
    idx = codes.index(row.gold)
    margin = x[idx] - np.delete(x, idx).max()
    if not np.isclose(margin, row.margin):
        raise ValueError("Margin mismatch")
    return margin > 0


def audit(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    panels = json.loads((folder / "panels.json").read_text())
    if not (
        status["complete"]
        and status["manifest"] == digest(manifest)
        and all(manifest[k] == digest(panels[k]) for k in ("dev", "fits"))
        and manifest["sources"] == {l: [s for s in LANGS if l != s] for l in LANGS}
    ):
        raise ValueError("Unexpected manifest or sources")
    axes = torch.load(folder / "axes.pt", map_location="cpu", weights_only=True)
    table = pd.read_parquet(folder / "interventions.parquet")
    if len(table) != status["trial_count"] or set(table.arm) != set(ARMS):
        raise ValueError("Incomplete interventions")
    table["ok"] = [strict(r) for r in table.itertuples()]
    prompts = {r["render_id"]: r for rows in panels["dev"].values() for r in rows}
    if (
        len(prompts) != 2016
        or len(table) != len(prompts) * len(ARMS)
        or table.duplicated(["render_id", "arm"]).any()
    ):
        raise ValueError("Missing or repeated trial")
    for p in prompts.values():
        if hashlib.sha256(p["text"].encode()).hexdigest() != p["prompt_checksum"]:
            raise ValueError("Prompt text changed")
    for r in table.itertuples():
        p = prompts[r.render_id]
        if (
            any(
                p[k] != getattr(r, k)
                for k in (
                    "language",
                    "world_id",
                    "query",
                    "cluster",
                    "visible",
                    "gold",
                    "prompt_checksum",
                )
            )
            or list(r.codes) != p["codes"]
            or list(r.code_ids) != p["code_ids"]
        ):
            raise ValueError("Mismatched prompt")
    for lang in LANGS:
        state = axes[lang]
        for field in ("axis", "random"):
            np.testing.assert_allclose(state[field].norm(dim=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(
            (state["axis"] * state["random"]).sum(-1), 0.0, atol=1e-5
        )
        sub = table[table.language == lang]
        base = sub[sub.arm == "clean"].set_index("render_id")
        z = np.stack(base.before)
        for arm in ARMS:
            g = sub[sub.arm == arm].set_index("render_id").loc[base.index]
            np.testing.assert_array_equal(np.stack(g.before), z)
            request = z
            if arm.startswith("erase"):
                request = np.broadcast_to(state["center"].numpy(), z.shape)
            if arm.startswith("shuffle"):
                donor = base.loc[g.shuffle_from]
                if not (
                    set(g.shuffle_from) == set(g.index)
                    and np.array_equal(donor["query"].values, g["query"].values)
                    and np.array_equal(donor.cluster.values, g.cluster.values)
                    and (donor.world_id.values != g.world_id.values).all()
                    and np.sum(donor.visible.values != g.visible.values) == len(g) // 2
                ):
                    raise ValueError("Bad assignment")
                request = np.stack(donor.before)
            np.testing.assert_array_equal(np.stack(g.requested), request)
            np.testing.assert_allclose(np.stack(g.dose), np.abs(request - z), atol=1e-5)
            if arm.endswith("_restore"):
                original = (
                    sub[sub.arm == arm.removesuffix("_restore")]
                    .set_index("render_id")
                    .loc[base.index]
                )
                np.testing.assert_array_equal(
                    np.stack(g.disrupted), np.stack(original.after)
                )
            elif arm != "clean":
                np.testing.assert_array_equal(np.stack(g.disrupted), np.stack(g.after))
            if arm == "clean":
                np.testing.assert_array_equal(np.stack(g.after), z)
            if arm in ("erase", "shuffle"):
                requested_norm = np.linalg.norm(request - z)
                if (
                    requested_norm == 0
                    or np.linalg.norm(np.stack(g.after) - request)
                    > 0.05 * requested_norm
                ):
                    raise ValueError(
                        "Projection failed to reach the intended coordinates"
                    )
                actual = np.linalg.norm(np.stack(g.applied_norm))
                sham = sub[sub.arm == arm + "_random"]
                ratio = (
                    np.linalg.norm(np.stack(sham.applied_norm)) / actual
                    if actual
                    else 0
                )
                if not 0.95 <= ratio <= 1.05:
                    raise ValueError("Sham dose diverged after casting")
    return table


def paired_rate(deltas, eligible, cluster):
    """Resample linked world pairs, preserving empty clusters and all arms."""
    if (
        set(cluster) != set(range(28))
        or len(cluster) != len(deltas)
        or len(eligible) != len(deltas)
    ):
        raise ValueError("Expected 28 linked clusters")
    rng = np.random.default_rng(31)
    draws = rng.integers(28, size=(5000, 28))
    den = np.bincount(cluster, weights=eligible.astype(float))
    numerator = np.bincount(cluster, weights=deltas * eligible)
    if not den.sum():
        return np.nan, np.nan, np.nan, 0
    n = den[draws].sum(1)
    valid = n > 0
    samples = numerator[draws].sum(1)[valid] / n[valid]
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return numerator.sum() / den.sum(), lo, hi, valid.sum()


def summarize(table):
    counts, effects, screens = [], [], []
    for lang in LANGS:
        ref = {}
        for q in QUERIES:
            queries = table[(table.language == lang) & (table["query"] == q)]
            panels = {
                a: queries[queries.arm == a]
                .set_index(["world_id", "visible"])
                .sort_index()
                for a in ARMS
            }
            base = panels["clean"]
            eligible = base.ok.to_numpy()
            clusters = base.cluster.to_numpy()
            visible = base.index.get_level_values("visible").to_numpy()
            if len(base) != 112 or not np.array_equal(
                visible, np.tile([False, True], 56)
            ):
                raise ValueError("Unpaired query")
            if not np.all(clusters.reshape(-1, 4) == np.arange(28)[:, None]):
                raise ValueError("Incorrect clustering")
            expected_changed = q in ("observer", "visibility", "preference")
            if not (
                (base.gold.to_numpy()[::2] != base.gold.to_numpy()[1::2])
                == expected_changed
            ).all():
                raise ValueError("Wrong changed-answer denominator")
            for arm, g in panels.items():
                if not g.index.equals(base.index) or not g.gold.equals(base.gold):
                    raise ValueError("Arm misalignment")
                ok = g.ok.to_numpy()
                stable = (g.pred == base.pred).to_numpy()
                tie = g.margin.to_numpy() == 0
                control_correct = eligible & ok
                row = {
                    "language": lang,
                    "query": q,
                    "arm": arm,
                    "n": len(g),
                    "pairs": len(g) // 2,
                    "changed_pairs": 56 if expected_changed else 0,
                    "both": ok.reshape(-1, 2).all(1).sum(),
                    "correct": ok.sum(),
                    "ties": tie.sum(),
                    "eligible": eligible.sum(),
                    "lost": (eligible & ~ok).sum(),
                    "lost_ties": (eligible & tie).sum(),
                    "gained": (~eligible & ok).sum(),
                    "stable": stable.sum(),
                    "remained_correct": control_correct.sum(),
                    "mean_margin": g.margin.mean(),
                    "margin_shift": (g.margin - base.margin).mean(),
                    "mean_outside": g.outside.mean(),
                    "mean_requested_norm": np.linalg.norm(
                        np.stack(g.dose), axis=1
                    ).mean(),
                    "mean_actual_norm": np.linalg.norm(
                        np.stack(g.applied_norm), axis=1
                    ).mean(),
                    "low_correct": ok[~visible].sum(),
                    "high_correct": ok[visible].sum(),
                    "low_eligible": eligible[~visible].sum(),
                    "high_eligible": eligible[visible].sum(),
                }
                z = np.stack(g.before)
                requested = np.stack(g.requested)
                after = np.stack(g.after)
                goal = requested if arm in ("erase", "shuffle") else z
                row["relative_projection_error"] = np.linalg.norm(after - goal) / max(
                    1e-10, np.linalg.norm(requested - z)
                )
                counts.append(row)
                ref[q, arm] = row
            for arm in ("erase", "shuffle"):
                for contrast, name in (
                    ("loss_over_random", arm + "_random"),
                    ("recovery", arm + "_restore"),
                    ("loss", "clean"),
                ):
                    diff = panels[name].ok.to_numpy().astype(int) - panels[
                        arm
                    ].ok.to_numpy().astype(int)
                    for subset, mask in (
                        ("correct", eligible),
                        ("all", np.ones_like(eligible)),
                        ("both_correct", np.repeat(eligible.reshape(-1, 2).all(1), 2)),
                    ):
                        point, lo, hi, draws = paired_rate(diff, mask, clusters)
                        effects.append(
                            {
                                "language": lang,
                                "query": q,
                                "arm": arm,
                                "contrast": contrast,
                                "subset": subset,
                                "clusters": 28,
                                "eligible": mask.sum(),
                                "delta": point,
                                "lo": lo,
                                "hi": hi,
                                "valid_draws": draws,
                            }
                        )
        clean = ref["observer", "clean"]
        for arm in ("erase", "shuffle"):
            control_min = min(ref[q, arm]["stable"] for q in CONTROLS)
            limits = {
                e["contrast"]: e["lo"]
                for e in effects
                if e["language"] == lang
                and e["query"] == "observer"
                and e["arm"] == arm
                and e["subset"] == "correct"
            }
            competent = (
                clean["both"] >= 42
                and min(clean["correct"], ref["physical", "clean"]["correct"]) >= 90
            )
            screens.append(
                {
                    "language": lang,
                    "arm": arm,
                    "clean_pairs": clean["both"],
                    "pairs": 56,
                    "competent": competent,
                    "loss_lo": limits["loss_over_random"],
                    "recovery_lo": limits["recovery"],
                    "worst_stable": control_min,
                    "control_denominator": 112,
                    "screen": competent
                    and control_min >= 101
                    and limits["loss_over_random"] > 0
                    and limits["recovery"] > 0,
                }
            )
    return pd.DataFrame(counts), pd.DataFrame(effects), pd.DataFrame(screens)


def shuffle_conditions(table):
    """Post hoc check that loss requires opposite rather than same-value donors."""
    rows = []
    for lang in LANGS:
        g = table[(table.language == lang) & (table["query"] == "observer")]
        base = g[g.arm == "clean"].set_index("render_id")
        swap = g[g.arm == "shuffle"].set_index("render_id").loc[base.index]
        different = (
            base.loc[swap.shuffle_from].visible.to_numpy() != base.visible.to_numpy()
        )
        if different.sum() != 56:
            raise ValueError("Unbalanced assignment")
        for mask, label in [(different, "different"), (~different, "same")]:
            eligible = base.ok & mask
            rows.append(
                {
                    "language": lang,
                    "condition": label,
                    "n": mask.sum(),
                    "eligible": eligible.sum(),
                    "lost": (eligible & ~swap.ok).sum(),
                    "correct": (mask & swap.ok).sum(),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = audit(args.folder)
    counts, effects, screens = summarize(table)
    args.out.mkdir(exist_ok=False, parents=True)
    for name, data in (("counts", counts), ("effects", effects), ("screens", screens)):
        data.to_csv(args.out / (name + ".csv"), index=False)
    shuffle_conditions(table).to_csv(args.out / "shuffle-conditions.csv", index=False)
    print(screens.to_string(index=False))
    print(
        counts[counts["query"] == "observer"][
            [
                "language",
                "arm",
                "correct",
                "both",
                "lost",
                "lost_ties",
                "gained",
                "stable",
                "relative_projection_error",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
