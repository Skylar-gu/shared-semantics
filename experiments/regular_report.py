"""Rescore archived Apertus runs using only the ordinary mover question.

The observer and physical competence gates are unchanged. Strict target wins
exclude ties. Stability is equality of forced choices using the recorded first-
option tie convention. Each bootstrap draw resamples 96 entire recipient and
matched donor histories, shared across languages, arms and ages. The letter
panels have separate designs and no selection/check split.
"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ("en", "fr")
QUESTIONS = ("observer", "original_mover", "physical")
ARMS = ("swap", "same", "random", "reverse")
SPLITS = ("select", "check")
LETTERS = ("coded", "direct")
PERM = np.random.default_rng(31).permutation(96)
DRAWS = np.random.default_rng(31).multinomial(96, [1 / 96] * 96, size=5000)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def load_scores(path, prompts, donor=False):
    """Match prompts by key, independently recover choices and strict margins."""
    qs = QUESTIONS[:1] if donor else QUESTIONS
    panel = [r for r in prompts if r["query"] in qs]
    worlds = sorted({r["world_id"] for r in panel})
    if len(worlds) != 96 or [int(w[-3:]) for w in worlds] != list(range(96)):
        raise ValueError(f"{path}: invalid histories")
    ordered = list(product(worlds, (False, True), qs))
    by_key = {(p["world_id"], p["visible"], p["query"]): p for p in panel}
    raw = pd.read_parquet(path)
    frame = raw[raw["query"].isin(qs)].set_index(["world_id", "visible", "query"])
    if (
        len(panel) != len(ordered)
        or len(frame) != len(ordered)
        or not frame.index.is_unique
    ):
        raise ValueError(f"{path}: missing or duplicate prompts")
    frame = frame.loc[ordered]
    rows = [by_key[k] for k in ordered]
    for field in ("prompt_checksum", "idx", "render_id", "gold", "physical"):
        np.testing.assert_array_equal(frame[field].to_numpy(), [r[field] for r in rows])
    shape = (96, 2, len(qs))
    choices = np.array([r["codes"].index(r["gold"]) for r in rows])
    replay = np.array(
        [(int(w[-3:]) % 2) ^ int(q == "observer" and not v) for w, v, q in ordered]
    )
    np.testing.assert_array_equal(choices, replay)
    if not donor:
        np.testing.assert_array_equal(
            frame.idx.to_numpy(), np.repeat(PERM, 2 * len(qs))
        )
    logits = np.stack(frame.logits)
    if not np.isfinite(logits).all() or logits.shape != (len(ordered), 2):
        raise ValueError(f"{path}: invalid logits")
    margin = (logits[:, 0] - logits[:, 1]) * (1 - 2 * choices)
    np.testing.assert_allclose(frame.margin, margin)
    return margin.reshape(shape), np.argmax(logits, axis=1).reshape(shape)


def count(row, name, indicator, mask=None):
    """Store counts and two-sided percentile bounds, retaining undefined draws."""
    if mask is None:
        mask = np.ones_like(indicator, dtype=bool)
    if mask.shape != indicator.shape or mask.shape[0] != 96:
        raise ValueError("Mismatched bootstrap clusters")
    hit = indicator & mask
    row[name] = int(hit.sum())
    numerator = DRAWS @ hit.reshape(96, -1).sum(axis=1)
    denominator = DRAWS @ mask.reshape(96, -1).sum(axis=1)
    rates = numerator / np.where(denominator, denominator, np.nan)
    row[name + "_lo"], row[name + "_hi"] = np.quantile(rates, [0.025, 0.975])
    return rates


def behavior(base, valid):
    m, _ = base
    correct = m > 0
    eligible = correct[:, :, 0] & valid[PERM, None]
    row = {
        "n": 192,
        "pairs": 96,
        "donors": int(valid.sum()),
        "eligible": int(eligible.sum()),
        "add_n": int(eligible[:, 0].sum()),
        "remove_n": int(eligible[:, 1].sum()),
    }
    for i, name in enumerate(QUESTIONS):
        count(row, name, correct[:, :, i])
        row[name + "_ties"] = int((m[:, :, i] == 0).sum())
    count(row, "paired", correct[:, :, 0].all(axis=1))
    row["competent"] = (
        min(row["observer"], row["physical"]) >= 154 and row["paired"] >= 72
    )
    row["competent_bounds"] = (
        min(row["observer_lo"], row["physical_lo"]) >= 0.8 and row["paired_lo"] >= 0.75
    )
    return row, eligible


def arm_metrics(base, edited, eligible, common):
    margin, pred = edited
    stable = base[1] == pred
    row = {
        "n": 192,
        "eligible": int(eligible.sum()),
        "common_eligible": int(common.sum()),
    }
    for i, name in enumerate(QUESTIONS):
        count(row, name + "_stable", stable[:, :, i])
        count(row, name + "_correct", margin[:, :, i] > 0)
    win = margin[:, :, 0] < 0
    keep = stable[:, :, 1:].all(axis=2)
    row.update(
        ties=int(((margin[:, :, 0] == 0) & eligible).sum()),
        all_hits=int(win.sum()),
        switches=int(((base[0][:, :, 0] > 0) & win).sum()),
        common_wins=int((win & common).sum()),
        add_n=int(eligible[:, 0].sum()),
        remove_n=int(eligible[:, 1].sum()),
    )
    rates = count(row, "wins", win, eligible)
    count(row, "joint", win & keep, eligible)
    count(row, "add", win[:, 0], eligible[:, 0])
    count(row, "remove", win[:, 1], eligible[:, 1])
    return row, rates


def gates(clean, arms, rates, reference=None):
    """Screen the raw arm first. Local prerequisites are applied separately."""
    swap = arms["swap"]
    same = arms["same"]
    row = {
        **clean,
        **swap,
        "same": same["observer_stable"],
        "same_lo": same["observer_stable_lo"],
        "same_hi": same["observer_stable_hi"],
    }
    n = swap["eligible"]
    for k in ("random", "reverse"):
        row[k + "_wins"] = arms[k]["wins"]
    lead = row["wins"] - max(row["random_wins"], row["reverse_wins"])
    sham = rates["swap"] - np.maximum(rates["random"], rates["reverse"])
    row["sham_lead"] = lead / n if n else np.nan
    row["sham_lo"], row["sham_hi"] = np.quantile(sham, [0.025, 0.975])
    row["sham_pass"] = lead >= 0.3 * n and row["sham_lo"] > 0
    row["stability_pass"] = (
        min(row["original_mover_stable"], row["physical_stable"], row["same"]) >= 173
    )
    row["target_pass"] = min(row["add"], row["remove"]) > 0 and row["wins"] >= 0.7 * n
    gap_ok = True
    if reference is not None:
        local, local_rates = reference
        row["gap"] = (local["wins"] - row["wins"]) / n if n else np.nan
        row["gap_lower"], row["gap_upper"] = np.quantile(
            local_rates - rates["swap"], [0.05, 0.95]
        )
        gap_ok = row["gap_upper"] <= 0.10
    row["screen"] = all(
        (
            clean["competent"],
            row["target_pass"],
            row["stability_pass"],
            row["sham_pass"],
            gap_ok,
        )
    )
    row["bounds"] = (
        row["screen"]
        and clean["competent_bounds"]
        and row["wins_lo"] >= 0.7
        and min(
            row["original_mover_stable_lo"], row["physical_stable_lo"], row["same_lo"]
        )
        >= 0.90
    )
    return row


def prior_basis(mode, lang):
    return "native" if mode == "native" and lang == "fr" else "local"


def qualify(rows):
    """Do not qualify cross-language cells retroactively from a single split."""
    local = {
        (r["age"], r["split"], r["target"], r["basis"]): r
        for r in rows
        if r["source"] == r["target"]
    }
    for row in rows:
        mode = row["basis"]
        cross = row["source"] != row["target"]
        letters = row["split"] in LETTERS
        splits = [row["split"]] if letters else SPLITS
        prereqs = []
        for split, lang in product(splits, LANGS if cross else [row["target"]]):
            basis = mode if letters or not cross else prior_basis(mode, lang)
            prereqs.append(local.get((row["age"], split, lang, basis), {}))
        row["required_locals"] = all(p.get("screen", False) for p in prereqs)
        row["required_local_bounds"] = all(p.get("bounds", False) for p in prereqs)
        row["qualified"] = row["required_locals"] and row["screen"]
        row["qualified_bounds"] = row["required_local_bounds"] and row["bounds"]
        if not row["measured"]:
            row["status"] = "untested"
        elif cross and not row["required_locals"]:
            row["status"] = "exploratory only"
        elif row["qualified"]:
            row["status"] = "screen passed"
        else:
            row["status"] = "screen missed"


def comparisons(split):
    if split in LETTERS:
        return [
            (s, t, "native")
            for s, t in [("en", "en"), ("fr", "fr"), LANGS, LANGS[::-1]]
        ]
    return [
        ("en", "en", "local"),
        ("fr", "fr", "local"),
        ("fr", "fr", "native"),
        *(
            (s, t, b)
            for (s, t), b in product([LANGS, LANGS[::-1]], ("native", "mapped"))
        ),
    ]


def prefix(split, src, tgt, basis):
    if split in LETTERS:
        return f"{split}-{src}-{tgt}"
    pair = tgt if src == tgt else f"{src}-{tgt}"
    return f"{split}-{pair}-{basis}"


def load_run(folder):
    manifest, status, panels = [
        json.loads((folder / f"{k}.json").read_text())
        for k in ("manifest", "status", "panels")
    ]
    if (
        not status["complete"]
        or status["manifest"] != digest(manifest)
        or manifest["panel_hash"] != digest(panels)
        or manifest["block"] != 7
    ):
        raise ValueError(f"{folder}: incomplete or incorrect panel")
    return manifest, panels


def report(ages, root, out, codes=False):
    clean, arms, summary = [], [], []
    tasks = []
    shared_hashes = set()
    masks = {}
    for age in sorted(set(ages)):
        folder = root / f"transfer-{age}"
        meta, panels = load_run(folder)
        shared_hashes.add(meta["panel_hash"])
        if int(meta["age"]) != age:
            raise ValueError("Age mismatch")
        for split in SPLITS:
            valid = np.ones(96, dtype=bool)
            for lang in LANGS:
                scores = load_scores(
                    folder / f"{split}-{lang}-donors.parquet",
                    panels[lang][split + "_donor"],
                    True,
                )
                valid &= (scores[0] > 0).all(axis=(1, 2))
            tasks.append(
                (age, folder, split, valid, {l: panels[l][split] for l in LANGS})
            )
    if len(shared_hashes) != 1:
        raise ValueError("Age panels differ")
    if codes:
        folder = root / "apertus-codes"
        meta, panels = load_run(folder)
        for name, value in meta["frozen"].items():
            if (
                hashlib.sha256(
                    (root / "transfer-15000" / name).read_bytes()
                ).hexdigest()
                != value
            ):
                raise ValueError("Changed donor input")
        valid = next(v for a, _, s, v, _ in tasks if a == 15000 and s == "check")
        np.testing.assert_array_equal(np.flatnonzero(valid), meta["valid_donors"])
        tasks.extend((15000, folder, s, valid, panels[s]) for s in LETTERS)
    bases = {}
    for age, folder, split, valid, panel in tasks:
        for lang in LANGS:
            tag = prefix(split, lang, lang, "local")
            base = load_scores(folder / f"{tag}-clean.parquet", panel[lang])
            counts, eligible = behavior(base, valid)
            entry = dict(age=age, split=split, target=lang, **counts)
            clean.append(entry)
            bases[age, split, lang] = (base, entry, eligible)
            masks.setdefault((split, lang), []).append(eligible)
    common = {k: np.logical_and.reduce(v) for k, v in masks.items()}
    for age, folder, split, valid, panel in tasks:
        local = {}
        for src, tgt, basis in comparisons(split):
            base, info, eligible = bases[age, split, tgt]
            shared = common[split, tgt]
            info["common_eligible"] = int(shared.sum())
            label = {
                "age": age,
                "split": split,
                "source": src,
                "target": tgt,
                "basis": basis,
            }
            tag = prefix(split, src, tgt, basis)
            paths = {k: folder / f"{tag}-{k}.parquet" for k in ARMS}
            supplement = root / f"regular-transfer-{age}"
            if src != tgt and split in SPLITS and (supplement / "status.json").exists():
                info2 = json.loads((supplement / "status.json").read_text())
                if (
                    info2["parent"]
                    != json.loads((folder / "status.json").read_text())["manifest"]
                ):
                    raise ValueError("Invalid parent")
                if basis in info2["modes"]:
                    if any(p.exists() for p in paths.values()):
                        raise ValueError("Duplicate cross intervention")
                    paths = {k: supplement / f"{tag}-{k}.parquet" for k in ARMS}
                    if not all(p.is_file() for p in paths.values()):
                        raise ValueError("Incomplete supplement")
            if not any(p.exists() for p in paths.values()):
                summary.append(
                    {
                        **info,
                        **label,
                        "measured": False,
                        "screen": False,
                        "bounds": False,
                    }
                )
                continue
            stats, rates = {}, {}
            for arm, path in paths.items():
                scores = load_scores(path, panel[tgt])
                stats[arm], rates[arm] = arm_metrics(base, scores, eligible, shared)
                arms.append({**label, "arm": arm, **stats[arm]})
            ref = None
            if src == tgt:
                local[tgt, basis] = (stats["swap"], rates["swap"])
            else:
                ref = local[tgt, basis if split in LETTERS else prior_basis(basis, tgt)]
            summary.append(
                {**label, **gates(info, stats, rates, ref), "measured": True}
            )
    qualify(summary)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("behavior", clean), ("arms", arms), ("qualification", summary)]:
        path = out / f"regular-{name}.csv"
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(data).to_csv(tmp, index=False)
        tmp.replace(path)
        print(path, len(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ages", type=int, nargs="*")
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("reports/evidence/dec31"))
    parser.add_argument("--codes", action="store_true")
    args = parser.parse_args()
    ages = args.ages or [
        int(p.name.split("-")[-1])
        for p in args.root.glob("transfer-[0-9]*")
        if (p / "status.json").exists()
    ]
    if args.codes and 15000 not in ages:
        ages.append(15000)
    report(ages, args.root, args.out, args.codes)
