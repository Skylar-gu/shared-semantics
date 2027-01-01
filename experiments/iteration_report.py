"""Recount the donor-free controls and the timing study from raw records."""

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from calibration import fingerprint, summarize
from transport_report import bootstrap, read

from shared_computation.cli import digest


def status(folder):
    run = json.loads((folder / "status.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    if run["manifest"] != digest(manifest):
        raise ValueError(f"Manifest mismatch in {folder}")
    return run, manifest


def index(records):
    df = pd.DataFrame(records)
    frame = df.set_index(["world_id", "visible", "query"]).sort_index()
    if not frame.index.is_unique:
        raise ValueError("Duplicate query in arm")
    return frame


def compare(mapped, control):
    for k in ("gold", "cf_gold", "clean", "prompt_checksum", "donor"):
        if not mapped[k].equals(control[k]):
            raise ValueError(f"Recipient mismatch {k}")
    df = mapped[["donor", "gold", "cf_gold", "clean", "donor_ok", "pred"]].copy()
    df["alt"] = control.pred
    df = df.reset_index()
    df["within"] = df.pred == df.cf_gold
    df["cross"] = df.alt == df.cf_gold
    changed = df[df["query"] == "observer"]
    eligible = changed[changed.donor_ok & (changed.clean == changed.gold)]
    info = bootstrap(eligible)
    out = {
        "n": len(changed),
        "agree": int((changed.pred == changed.alt).sum()),
        "mapped": int(changed.within.sum()),
        "control": int(changed.cross.sum()),
        "n_eligible": info["n"],
        "matched_mapped": info["within"],
        "matched_control": info["cross"],
        "delta": info["gap"],
        "lo": info["lo"],
        "hi": info["hi"],
        "gain": int((eligible.within & ~eligible.cross).sum()),
        "loss": int((~eligible.within & eligible.cross).sum()),
        "n_all": len(df),
        "agree_all": int((df.pred == df.alt).sum()),
        "mean_norm": float(control.patch_norm.mean()),
        "mapped_norm": float(mapped.patch_norm.mean()),
        "mean_abs_margin_difference": float(
            (mapped.margin_shift - control.margin_shift)
            .abs()
            .loc[(slice(None), slice(None), "observer")]
            .mean()
        ),
    }
    for v, label in [(False, "add"), (True, "remove")]:
        g = eligible[eligible.visible == v]
        out[label + "_n"] = len(g)
        out[label + "_mapped"] = int(g.within.sum())
        out[label + "_control"] = int(g.cross.sum())
    for q in ["physical", "mover", "unrelated"]:
        g = df[df["query"] == q]
        out["stable_" + q] = int((g.alt == g.clean).sum())
        out["spoiled_" + q] = int(((g.alt != g.gold) & (g.clean == g.gold)).sum())
    return out


def signed(root, out):
    base = root / "transport-dev"
    folder = root / "signed"
    old, prior = status(base)
    current, manifest = status(folder)
    if manifest["inputs"]["prior"] != digest(prior) or manifest["inputs"][
        "alignment"
    ] != fingerprint(base / "maps.pt"):
        raise ValueError("Wrong baseline")
    records = read(folder / "predictions")
    if len(records) != 18 * 448 or len(current["results"]) != 18:
        raise ValueError("Incomplete controls")
    controls = {}
    for arm, group in pd.DataFrame(records).groupby("arm"):
        if summarize(group.to_dict(orient="records")) != current["results"][arm]:
            raise ValueError("Invalid arm")
        controls[arm] = index(group)
        if not all(
            codes[np.argmax(x)] == p
            for codes, x, p in zip(group.codes, group.logits, group.pred, strict=True)
        ):
            raise ValueError("Score mismatch")
    results = []
    for s, t in permutations(["en", "fr", "zh"], 2):
        label = f"{s}-{t}-mapped"
        rows = read(base / "predictions", label + "_*.json")
        if summarize(rows) != old["results"][label]:
            raise ValueError("Baseline changed")
        ref = index(rows)
        for name in ("fixed", "inverted", "mean_length", "donor_length"):
            src = t if name in ("fixed", "inverted") else s
            g = controls[f"{src}-{t}-{name}"]
            if (
                name in ("fixed", "inverted", "mean_length")
                and np.ptp(g.patch_norm.to_numpy()) > 1e-4
            ):
                raise ValueError("Nonconstant norm")
            if name == "donor_length" and not np.allclose(
                g.patch_norm, ref.patch_norm, rtol=3e-6
            ):
                raise ValueError("Unequal norms")
            results.append({"direction": s + "-" + t, "arm": name, **compare(ref, g)})
    pd.DataFrame(results).to_csv(out / "signed-controls.csv", index=False)


def timing(root, out):
    import factorial

    folder = root / "destination-timing"
    prior = root / "mechanism/factorial"
    current, manifest = status(folder)
    if manifest["inputs"]["prior"] != fingerprint(prior / "summary.json"):
        raise ValueError("Timing baseline changed")
    entries = []
    for lang in ("en", "fr", "zh"):
        old = read(prior / lang, "batch*.json")
        batches = [
            json.loads(path.read_text())
            for path in sorted((folder / lang).glob("batch*.json"))
        ]
        for layer in (4, 12, 20):
            rows = (
                old
                if layer == 20
                else [r for batch in batches for r in batch[str(layer)]]
            )
            if len(rows) != 192:
                raise ValueError("Incomplete timing data")
            for arm in ["measured", "sham"] if layer != 20 else ["measured"]:
                selected = rows
                if arm == "sham":
                    selected = [
                        {
                            **r,
                            "outcomes": {
                                **r["outcomes"],
                                "destination": r["outcomes"]["random_d"],
                                "joint": r["outcomes"]["random"],
                            },
                        }
                        for r in rows
                    ]
                s = factorial.summarize(selected)
                expected = (
                    current["results"][lang][str(layer)][arm]
                    if layer != 20
                    else json.loads((prior / "summary.json").read_text())[lang]
                )
                if not all(expected[k] == v for k, v in s.items()):
                    raise ValueError("Timing metrics changed")
                entry = {
                    "language": lang,
                    "layer": layer,
                    "arm": arm,
                    "n": s["edits"],
                    "all_queries": s["all_four_all_queries"],
                    "joint_selective": s["joint_selective"],
                    "observer_grid": s["interaction"]["observer"]["all_four_correct"],
                    "observer_seen_only": s["interaction"]["observer"]["seen_only"],
                }
                for edit in ["visibility", "destination", "joint"]:
                    for query in ["physical", "mover", "unrelated", "observer"]:
                        for key in ["hits", "preserved"]:
                            entry[f"{edit}_{query}_{key}"] = sum(
                                s[edit][query + "_" + v][key] for v in ("0", "1")
                            )
                for flag in ("0", "1"):
                    entry["destination_seen" + flag] = s["destination"][
                        "observer_" + flag
                    ]["hits"]
                    entry["joint_initially_seen" + flag] = s["joint"][
                        "observer_" + flag
                    ]["hits"]
                entries.append(entry)
    pd.DataFrame(entries).to_csv(out / "timing.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("reports/evidence/iteration"))
    p.add_argument("stages", nargs="+", choices=["signed", "timing"])
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name in args.stages:
        {"signed": signed, "timing": timing}[name](args.root, args.out)
