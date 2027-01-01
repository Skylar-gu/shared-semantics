"""Recompute development gaps on identical eligible recipient edits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from calibration import summarize

from shared_computation.cli import digest


def read(path, pattern="*.json"):
    return [r for f in sorted(path.glob(pattern)) for r in json.loads(f.read_text())]


def bootstrap(frame, seed=30, draws=5000):
    """Resample reciprocal pairs. Weight by eligible edits in each draw."""
    if len(frame) == 0:
        return {"n": 0}
    cluster = frame[["world_id", "donor"]].min(axis=1)
    grouped = frame.groupby(cluster)
    blocks = grouped[["within", "cross"]].sum()
    blocks["n"] = grouped.size()
    rng = np.random.default_rng(seed)
    values = blocks.to_numpy(dtype=float)
    a, b, n = values.sum(axis=0)
    out = {
        "n": int(n),
        "clusters": len(values),
        "within": int(a),
        "cross": int(b),
        "gap": (a - b) / n,
    }
    if len(values) > 1:
        counts = values[rng.integers(len(values), size=(draws, len(values)))].sum(
            axis=1
        )
        gaps = (counts[:, 0] - counts[:, 1]) / counts[:, 2]
        out.update(
            dict(
                zip(
                    ["lo", "hi", "upper95"],
                    np.quantile(gaps, [0.025, 0.975, 0.95]),
                    strict=True,
                )
            )
        )
    return out


def match(within, cross):
    index = ["world_id", "visible", "query"]
    a = within.set_index(index).sort_index()
    b = cross.set_index(index).sort_index()
    if not a.index.is_unique or not a.index.equals(b.index):
        raise ValueError("Unpaired predictions")
    for key in ["gold", "cf_gold", "clean", "donor", "prompt_checksum"]:
        if not a[key].equals(b[key]):
            raise ValueError("Mismatched recipient")
    changed = a.gold != a.cf_gold
    paired = a.loc[changed, ["donor"]].copy()
    paired["within"] = a.pred == a.cf_gold
    paired["cross"] = b.pred == b.cf_gold
    paired["eligible"] = (a.clean == a.gold) & a.donor_ok & b.donor_ok
    return paired.reset_index()


def transport(folder, out):
    status = json.loads((folder / "status.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    if status["manifest"] != digest(manifest):
        raise ValueError("Manifest mismatch")
    langs = list(manifest["inputs"]["scales"])
    records = read(folder / "predictions")
    df = pd.DataFrame(records)
    arms = sorted(df.arm.unique())
    if len(arms) != 4 * len(langs) ** 2 or len(df) != 448 * len(arms):
        raise ValueError("Incomplete run")
    for arm, g in df.groupby("arm"):
        if summarize(g.to_dict(orient="records")) != status["results"][arm]:
            raise ValueError("Invalid arm")
    df[["source", "target", "method"]] = df.arm.str.split("-", n=2, expand=True)
    df["site"] = "clause"
    df["block"] = 20
    df["rank_per_token"] = 1
    df["changed"] = df.cf_gold != df.gold
    df["eligible"] = df.changed & (df.clean == df.gold) & df.donor_ok
    df["hit"] = df.pred == df.cf_gold
    df["preserved"] = df.pred == df.clean
    df["scale"] = df.target.map(manifest["inputs"]["scales"])
    df.to_parquet(out / "interventions.parquet", index=False)
    summary = []
    for arm, g in df.groupby("arm"):
        s, t, method = arm.split("-", 2)
        ref = "native" if method.startswith("native") else "mapped"
        key = f"{t}-{t}-{ref}"
        aligned = match(df[df.arm == key], g)
        baseline = status["within"][f"{t}-{ref}"]
        source_ok = status["within"][f"{s}-{ref}"]
        data = status["results"][arm]
        controls = g[~g.changed]
        entry = {
            "arm": arm,
            "source": s,
            "target": t,
            "method": method,
            "target_gate": baseline,
            "source_gate": source_ok,
            "all_hits": data["all_hits"],
            "changed": data["n"],
            "eligible_hits": data["hits"],
            "eligible": data["eligible"],
            "iia": data["hits"] / data["eligible"] if data["eligible"] else None,
            "controls": len(controls),
            "specificity": controls.preserved.mean(),
            "control_accuracy": controls.correct.mean(),
            "outside": g.outside.mean(),
            "donor_copy": data["copy"],
            "margin_shift": g[g.changed].margin_shift.mean(),
            "mean_norm": g.patch_norm.mean(),
            **{f"stable_{q}": v for q, v in data["preserved"].items()},
        }
        for which, subset in [
            ("all", aligned),
            ("matched", aligned[aligned.eligible]),
            ("adding", aligned[aligned.eligible & ~aligned.visible]),
            ("removing", aligned[aligned.eligible & aligned.visible]),
        ]:
            stats = bootstrap(subset)
            entry.update({f"{which}_{k}": v for k, v in stats.items()})
        summary.append(entry)
    table = pd.DataFrame(summary)
    table.to_csv(out / "transport_summary.csv", index=False)
    return table


def summarize_calibration(folder, out):
    status = json.loads((folder / "status.json").read_text())
    entries = []
    for lang, results in status["results"].items():
        for split in ("dev", "fresh"):
            arm = results[split]
            for key, expected in [
                (f"scale{k}", v) for k, v in arm["trials"].items()
            ] + [(k, arm[k]) for k in ("random", "reverse")]:
                rows = read(folder / lang / split, key + "_*.json")
                s = summarize(rows)
                if s != expected:
                    raise ValueError("Calibration mismatch")
                entries.append(
                    {
                        "language": lang,
                        "split": split,
                        "arm": key,
                        "selected_scale": results["scale"],
                        **{
                            k: v
                            for k, v in s.items()
                            if not isinstance(v, (dict, list))
                        },
                        **{f"stable_{k}": v for k, v in s["preserved"].items()},
                        "add_hits": s["missed"][0],
                        "add_n": s["missed"][1],
                        "remove_hits": s["seen"][0],
                        "remove_n": s["seen"][1],
                        "mean_outside": np.mean([r["outside"] for r in rows]),
                    }
                )
    pd.DataFrame(entries).to_csv(out / "calibration.csv", index=False)


def swahili(folder, out):
    rows = pd.DataFrame(read(folder / "kiswahili"))
    g = rows[rows["query"] == "observer"]
    pairs = g.pivot(index=["template", "world_id"], columns="visible", values="correct")
    if pairs.shape != (576, 2) or pairs.isna().any().any():
        raise ValueError("Invalid Kiswahili pairs")
    by = pairs.all(axis=1).unstack("template")
    cols = []
    for left, right in [("original", "short"), ("short", "named")]:
        cols.extend((left + "-" + l, right + "-" + l) for l in ("sw", "en"))
    cols.extend((s + "-sw", s + "-en") for s in ("original", "short", "named"))
    entries = []
    for a, b in cols:
        diff = by[b].astype(int) - by[a].astype(int)
        rng = np.random.default_rng(30)
        lo, hi = np.quantile(
            rng.choice(diff, (5000, len(diff))).mean(axis=1), [0.025, 0.975]
        )
        entries.append(
            {
                "baseline": a,
                "variant": b,
                "pairs": len(diff),
                "gains": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
                "delta": diff.mean(),
                "lo": lo,
                "hi": hi,
            }
        )
    pd.DataFrame(entries).to_csv(out / "swahili-effects.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--calibration", type=Path)
    p.add_argument("--behavior", type=Path)
    p.add_argument("--transport", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.calibration:
        summarize_calibration(args.calibration, args.out)
    if args.behavior:
        swahili(args.behavior, args.out)
    if args.transport:
        transport(args.transport, args.out)
