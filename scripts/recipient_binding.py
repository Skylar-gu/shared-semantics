"""Cross-recipient agreement on the same mistakes, keeping whole layouts linked."""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import french_binding_report as stats
import numpy as np
import pandas as pd

LANGS = ("en", "fr", "zh")
ARMS = ("local", "fixed", "en", "fr", "zh", "natural", "same", "random")
RUNS = {
    l: Path("runs")
    / ("french-binding-jan01-v1" if l == "fr" else f"binding-{l}-jan01-v1")
    for l in LANGS
}


def schedule(reps=5000, seed=93):
    """Shuffle layout IDs, preserving the eight blocks and every inside-layout contrast."""
    rng = np.random.default_rng(seed)
    return (
        rng.random((reps, 8, 6)).argsort(-1) + 6 * np.arange(8)[None, :, None]
    ).reshape(reps, 48)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = p.argsort()
    return np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))[
        order.argsort()
    ]


def transitions(frame, arm):
    """Codes 1/2/3 are stationary, origin and remaining box. Zero means no change."""

    def role(col):
        return np.select(
            [frame[col] == frame.control_gold, frame[col] == frame.origin],
            [1, 2],
            default=3,
        )

    a, b = role("clean"), role(arm)
    return np.where(a == b, 0, 10 * a + b)


def agreement(x, y, perms):
    if x.shape != y.shape or x.ndim != 2 or len(x) != 48:
        raise ValueError("Mismatched layouts")
    # Pairwise counts per pair of layouts let each permutation retain all linked rows.
    a, b = (x != 0).astype(int), (y != 0).astype(int)
    matrix = a @ b.T
    both = int(matrix.trace())
    null = matrix[np.arange(48), perms].sum(axis=1)
    exact = int(((x == y) & (x != 0)).sum())
    union = int(a.sum() + b.sum() - both)
    return {
        "n": x.size,
        "a_changed": a.sum(),
        "b_changed": b.sum(),
        "both": both,
        "union": union,
        "jaccard": both / union if union else np.nan,
        "exact": exact,
        "null_mean": null.mean(),
        "null_low": np.quantile(null, 0.025),
        "null_high": np.quantile(null, 0.975),
        "p": (1 + (null >= both).sum()) / (1 + len(null)),
    }


def frames_checked(frames):
    ordered = {}
    for lang in LANGS:
        frame = frames[lang].sort_values(stats.KEY).reset_index(drop=True)
        if len(frame) != 1536 or frame.duplicated(stats.KEY).any():
            raise ValueError("Missing or repeated question")
        for col in (*stats.KEY, "world_id", "origin", "control_gold"):
            if ordered and not frame[col].equals(ordered["en"][col]):
                raise ValueError(f"Unmatched {col}")
        ordered[lang] = frame
    return ordered


def compare(frames):
    frames = frames_checked(frames)
    perms = schedule()
    result = []
    for arm in ARMS:
        arrays = {
            l: transitions(f, l if arm == "local" else arm) for l, f in frames.items()
        }
        for scope in ("all", "occupied", "empty"):
            selected = np.ones(1536, dtype=bool)
            if scope != "all":
                selected &= frames["en"].shared.to_numpy() == (scope == "occupied")
            if arm == "natural":
                selected &= ~frames["en"].visible.to_numpy()
            for a, b in combinations(LANGS, 2):
                counts = agreement(
                    *(arrays[l][selected].reshape(48, -1) for l in (a, b)), perms
                )
                result.append({"arm": arm, "scope": scope, "a": a, "b": b, **counts})
    table = pd.DataFrame(result)
    primary = table.arm.eq("local") & table.scope.eq("all")
    table.loc[primary, "p_holm"] = holm(table.loc[primary, "p"])
    return table


def summarize(frames):
    rows = []
    for l, f in frames.items():
        for label, subset in [
            ("all", f),
            ("empty", f[~f.shared]),
            ("occupied", f[f.shared]),
        ]:
            r = stats.summary(subset)
            rows.append(
                {
                    "language": l,
                    "scope": label,
                    **r,
                    **{
                        "local_" + k.removeprefix(l + "_"): v
                        for k, v in r.items()
                        if k.startswith(l + "_")
                    },
                }
            )
    return pd.DataFrame(rows)


def replay(run, parent, lang):
    t = pd.read_parquet(run / "predictions.parquet")
    old = pd.read_parquet(parent / "interventions.parquet")
    rows = []
    for arm in ("clean", *stats.EDITS):
        src = arm if arm in LANGS else lang
        condition = "opposite" if arm in (*LANGS, "clean") else arm
        ref = old[(old.target == lang) & (old.arm == condition) & (old.source == src)]
        for query in ("observer", "unrelated"):
            subset = t[(t.arm == arm) & (t["query"] == query)]
            merged = subset.merge(
                ref,
                on="prompt_checksum",
                suffixes=("_new", "_old"),
                validate="one_to_one",
            )
            if len(merged) != 96:
                raise ValueError("No matching anchors")
            orig = merged.clean if arm == "clean" else merged.pred_old
            rows.append(
                {
                    "language": lang,
                    "arm": arm,
                    "query": query,
                    "n": len(merged),
                    "choice_matches": (orig == merged.pred_new).sum(),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frames = {}
    replays = []
    effects = []
    hashes = {}
    for lang, run in RUNS.items():
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest.get("target", "fr") != lang:
            raise ValueError("Mismatched recipient")
        hashes[lang] = hashlib.sha256(
            (run / "predictions.parquet").read_bytes()
        ).hexdigest()
        f = stats.annotate(stats.assemble(run, stats.PARENT))
        frames[lang] = f
        replays.extend(replay(run, stats.PARENT, lang))
        draws = np.random.default_rng(93).multinomial(48, [1 / 48] * 48, 5000)
        for k in stats.FACTORS:
            for field in (
                lang + "_change",
                lang + "_loss",
                "natural_change",
                "common_change",
                "fixed_change",
            ):
                effects.append({"language": lang, **stats.paired(f, k, field, draws)})
    paired = compare(frames)
    summary = summarize(frames)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, g in {
        "agreement": paired,
        "summary": summary,
        "replay": pd.DataFrame(replays),
        "effects": pd.DataFrame(effects),
    }.items():
        g.to_csv(args.out / (name + ".csv"), index=False)
    for l, f in frames.items():
        f.to_csv(args.out / (l + ".csv"), index=False)
    (args.out / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(
        summary[
            [
                "language",
                "scope",
                "n",
                "local_change",
                "natural_change",
                "common_change",
                "donor_disagree",
            ]
        ].to_string(index=False)
    )
    print(paired[paired.p_holm.notna()].to_string(index=False))


if __name__ == "__main__":
    main()
