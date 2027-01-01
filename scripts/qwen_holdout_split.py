"""CPU recount of Qwen's frozen 48/48 lexical split. No pooled decision."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ("en", "fr", "zh")
QUESTIONS = ("observer", "unrelated", "physical", "mover")
ARMS = ("opposite", "same", "random", "reverse", "fixed", "identity")
SPLITS = {"qualification": slice(0, 48), "validation": slice(48, 96)}
DRAWS = np.random.default_rng(93).multinomial(48, [1 / 48] * 48, 5000)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def margins(logits, codes, labels):
    """Correct means strictly above both alternatives, independent of argmax ties."""
    require(
        logits.shape == codes.shape
        and logits.shape[-1] == 3
        and np.isfinite(logits).all(),
        "Bad options",
    )
    match = codes == labels[..., None]
    require((match.sum(-1) == 1).all(), "Invalid answer")
    return np.where(match, logits, -np.inf).max(-1) - np.where(
        match, -np.inf, logits
    ).max(-1)


def donor_mask(rows):
    by_key = {(r["world_id"], r["visible"]): r for r in rows}
    keys = list(
        product([f"pictured-dev-93-donor-{i:03d}" for i in range(96)], (False, True))
    )
    require(
        len(rows) == len(by_key) == 192 and set(by_key) == set(keys),
        "Wrong donor panel",
    )
    ordered = [by_key[k] for k in keys]
    require(all(r["query"] == "observer" for r in ordered), "Unexpected donor question")
    get = lambda name: np.array([r[name] for r in ordered])
    scores = margins(get("logits"), get("codes"), get("gold"))
    np.testing.assert_array_equal(scores, get("margin"))
    return (scores > 0).reshape(96, 2).all(1)


def read_arm(frame, donor_valid, reference):
    """Canonical history × access × question order, independent of file order."""
    keys = list(
        product(
            [f"pictured-dev-93-recipient-{i:03d}" for i in range(96)],
            (False, True),
            QUESTIONS,
        )
    )
    g = frame.set_index(["world_id", "visible", "query"])
    require(
        len(g) == len(keys) and g.index.is_unique and set(g.index) == set(keys),
        "Unpaired histories",
    )
    g = g.loc[keys]
    require(
        g.donor.tolist() == [w.replace("-recipient-", "-donor-") for w, _, _ in keys],
        "Unmatched donor",
    )
    np.testing.assert_array_equal(g.donor_ok, np.repeat(donor_valid, 8))
    # Every arm must retain the clean prompt and the exact code ordering.
    shared = g[
        ["prompt_checksum", "gold", "cf_gold", "clean_margin", "recipient_pair_ok"]
    ]
    codes = np.stack(g.codes)
    base = np.stack(g.clean_logits)
    if reference:
        require(shared.equals(reference[0]), "Changed recipient")
        np.testing.assert_array_equal(reference[1], codes)
        np.testing.assert_array_equal(reference[2], base)
    else:
        reference.extend([shared, codes, base])
    clean = margins(base, codes, g.gold.to_numpy()).reshape(96, 2, 4)
    np.testing.assert_array_equal(clean.ravel(), g.clean_margin)
    np.testing.assert_array_equal(
        (clean[:, :, 0] > 0).all(1).repeat(8), g.recipient_pair_ok
    )
    np.testing.assert_array_equal(
        g.cf_gold.to_numpy().reshape(96, 2, 4),
        g.gold.to_numpy().reshape(96, 2, 4)[:, ::-1],
    )
    require(
        np.array_equal(g.gold.ne(g.cf_gold), np.tile([True, False, False, False], 192)),
        "Wrong query effects",
    )
    logits = np.stack(g.logits)
    actual = margins(logits, codes, g.cf_gold.to_numpy()).reshape(96, 2, 4)
    pred, orig = logits.argmax(-1), base.argmax(-1)
    np.testing.assert_array_equal(g.pred, codes[np.arange(len(g)), pred])
    np.testing.assert_array_equal(g.clean, codes[np.arange(len(g)), orig])
    return {
        "clean": clean,
        "actual": actual,
        "stable": (pred == orig).reshape(96, 2, 4),
        "pred": pred.reshape(96, 2, 4)[:, :, 0],
        "copy": g.donor_copy.to_numpy().reshape(96, 2, 4)[:, :, 0],
    }


def limits(events, mask):
    """Apply identical cluster draws to both flips and every arm."""
    numer = DRAWS @ (events & mask).sum(1)
    denom = DRAWS @ mask.sum(1)
    return numer[denom > 0] / denom[denom > 0]


def quantile(values, p):
    return float(np.quantile(values, p)) if len(values) else np.nan


def measure(arm, mask):
    clean, actual, stable = (arm[k] for k in ("clean", "actual", "stable"))
    strict = actual[:, :, 0] > 0
    ties = actual[:, :, 0] == 0
    keep = stable[:, :, 1:].all(-1)
    safe = mask & (clean[:, :, 1:] > 0).all(-1)
    both = mask & (clean[:, :, 0] > 0).all(1)[:, None]
    rates = limits(strict, mask)
    all_rates = limits(strict, np.ones_like(mask))
    result = {
        "pairs": len(mask),
        "n": mask.size,
        "eligible": mask.sum(),
        "clusters": mask.any(1).sum(),
        "wins": (strict & mask).sum(),
        "ties": (ties & mask).sum(),
        "joint": (strict & keep & mask).sum(),
        "all_joint": (strict & keep).sum(),
        "all_wins": strict.sum(),
        "all_ties": ties.sum(),
        "all_lower": quantile(all_rates, 0.025),
        "all_upper": quantile(all_rates, 0.975),
        "both_eligible": both.sum(),
        "both_wins": (strict & both).sum(),
        "all_clean_n": safe.sum(),
        "all_clean_joint": (safe & (actual > 0).all(-1)).sum(),
        "add_n": mask[:, 0].sum(),
        "add": (mask[:, 0] & strict[:, 0]).sum(),
        "remove_n": mask[:, 1].sum(),
        "remove": (mask[:, 1] & strict[:, 1]).sum(),
        "donor_copy": arm["copy"].sum(),
        "clean_pairs": (clean[:, :, 0] > 0).all(1).sum(),
        "lower": quantile(rates, 0.025),
        "upper": quantile(rates, 0.975),
        "valid_draws": len(rates),
    }
    for j, q in enumerate(QUESTIONS):
        result[q + "_clean"] = (clean[:, :, j] > 0).sum()
        result[q + "_clean_ties"] = (clean[:, :, j] == 0).sum()
        stability = limits(stable[:, :, j], np.ones_like(mask))
        result[q + "_stable_low"] = quantile(stability, 0.025)
        result[q + "_stable_high"] = quantile(stability, 0.975)
        result[q + "_stable"] = stable[:, :, j].sum()
        if j:
            result[q + "_strict_after"] = (actual[:, :, j] > 0).sum()
            result[q + "_lost"] = ((clean[:, :, j] > 0) & (actual[:, :, j] <= 0)).sum()
            result[q + "_repaired"] = (
                (clean[:, :, j] <= 0) & (actual[:, :, j] > 0)
            ).sum()
    return result, rates


def failures(row):
    """Failures are in count units unless explicitly measured as a rate."""
    miss = {}

    def minimum(field, threshold):
        if row[field] < threshold:
            miss[field] = (row[field], ">=", threshold, threshold - row[field])

    minimum("observer_clean", 77)
    minimum("physical_clean", 77)
    minimum("clean_pairs", 36)
    minimum("eligible", 1)
    minimum("wins", (7 * row["eligible"] + 9) // 10)
    minimum("add", 1)
    minimum("remove", 1)
    for k in ("unrelated_stable", "physical_stable", "mover_stable", "same_stable"):
        minimum(k, 87)
    if row["donor_copy"] > 4:
        miss["donor_copy"] = (row["donor_copy"], "<=", 4, row["donor_copy"] - 4)
    minimum("lead", (3 * row["eligible"] + 9) // 10)
    if not row["sham_lower"] > 0:
        miss["sham_lower"] = (row["sham_lower"], ">", 0, -row["sham_lower"])
    if row["source"] != row["target"] and not row["gap_upper"] <= 0.10:
        miss["gap_upper"] = (row["gap_upper"], "<=", 0.10, row["gap_upper"] - 0.10)
    return miss


def evaluate(groups, donors, split, source, target):
    indices = SPLITS[split]
    require(
        source == target or split == "validation",
        "Foreign score on qualification histories",
    )

    def subset(src, arm):
        return {k: x[indices] for k, x in groups[src, target, arm].items()}

    reference = subset(target, "opposite")
    mask = (reference["clean"][:, :, 0] > 0) & (
        donors[source][indices] & donors[target][indices]
    )[:, None]
    context = {"split": split, "source": source, "target": target}
    rows, rates = {}, {}
    for arm in ARMS:
        a = subset(target if arm in ("fixed", "identity") else source, arm)
        stats, rates[arm] = measure(a, mask)
        rows[arm] = {**context, "arm": arm, **stats}
    x = rows["opposite"].copy()
    local = reference["actual"][:, :, 0] > 0
    diff = limits(local, mask) - rates["opposite"]
    sham = rates["opposite"] - np.maximum(rates["random"], rates["reverse"])
    fixed = subset(target, "fixed")
    translated = subset(source, "opposite")
    x.update(
        local=(local & mask).sum(),
        local_all=local.sum(),
        local_donor_pairs=donors[target][indices].sum(),
        source_donor_pairs=donors[source][indices].sum(),
        matched_donor_pairs=(donors[source][indices] & donors[target][indices]).sum(),
        gap=((local & mask).sum() - x["wins"]) / mask.sum() if mask.any() else np.nan,
        gap_lower=quantile(diff, 0.05),
        gap_upper=quantile(diff, 0.95),
        sham_lower=quantile(sham, 0.025),
        lead=x["wins"] - max(rows["random"]["wins"], rows["reverse"]["wins"]),
        random_wins=rows["random"]["wins"],
        reverse_wins=rows["reverse"]["wins"],
        fixed_agree=(fixed["pred"] == translated["pred"]).sum(),
        same_stable=rows["same"]["observer_stable"],
        same_stable_low=rows["same"]["observer_stable_low"],
        same_stable_high=rows["same"]["observer_stable_high"],
    )
    missed = failures(x)
    x.update(screen=not missed, failed=" ".join(missed))
    detail = [
        {
            **context,
            "criterion": k,
            "value": v,
            "required": op,
            "threshold": limit,
            "shortfall": delta,
        }
        for k, (v, op, limit, delta) in missed.items()
    ]
    return x, list(rows.values()), detail


def bank_counts(groups, donors, result):
    """Report each of the two validation vocabularies without changing any gate."""
    src, tgt = result["source"], result["target"]
    edited = groups[src, tgt, "opposite"]
    local = groups[tgt, tgt, "opposite"]
    rows = []
    for start in (48, 72):
        idx = slice(start, start + 24)
        valid = (donors[src][idx] & donors[tgt][idx])[:, None]
        mask = valid & (local["clean"][idx, :, 0] > 0)
        won = edited["actual"][idx, :, 0] > 0
        kept = edited["stable"][idx, :, 1:].all(-1)
        rows.append(
            {
                "source": src,
                "target": tgt,
                "first_index": start,
                "pairs": len(mask),
                "n": mask.size,
                "eligible": mask.sum(),
                "wins": (mask & won).sum(),
                "local": (mask & (local["actual"][idx, :, 0] > 0)).sum(),
                "joint": (mask & won & kept).sum(),
                "all_wins": won.sum(),
                "all_joint": (won & kept).sum(),
            }
        )
    for field in (
        "pairs",
        "n",
        "eligible",
        "wins",
        "local",
        "joint",
        "all_wins",
        "all_joint",
    ):
        require(
            sum(r[field] for r in rows) == result[field], "Inconsistent bank totals"
        )
    return rows


def analyze(table, donors):
    refs = {lang: [] for lang in LANGS}
    expected = {
        (s, t, a)
        for s, t in product(LANGS, repeat=2)
        for a in (ARMS if s == t else ARMS[:4])
    }
    grouped = table.groupby(["source", "target", "arm"], dropna=False)
    require(set(grouped.groups) == expected, "Missing or extra arms")
    groups = {}
    # Freeze all local decisions before considering foreign intervention outcomes.
    local, arms, reasons = [], [], []

    def load(s, t):
        for arm in ARMS if s == t else ARMS[:4]:
            groups[s, t, arm] = read_arm(
                grouped.get_group((s, t, arm)), donors[s], refs[t]
            )

    for lang in LANGS:
        load(lang, lang)
        for split in SPLITS:
            x, a, m = evaluate(groups, donors, split, lang, lang)
            local.append(x)
            arms.extend(a)
            reasons.extend(m)
    passed = {(r["target"], r["split"]): r["screen"] for r in local}
    for row in local:
        row["status"] = "point pass" if row["screen"] else "screen missed"
        row["language_pass"] = all(passed[row["target"], k] for k in SPLITS)
    transfer = []
    for source, target in product(LANGS, repeat=2):
        if source == target:
            continue
        load(source, target)
        x, a, m = evaluate(groups, donors, "validation", source, target)
        blocked = [
            f"{l}-{split}"
            for l, split in product([source, target], SPLITS)
            if not passed[l, split]
        ]
        x["failed_locals"] = " ".join(blocked)
        x["locals_pass"] = not blocked
        x["qualified"] = not blocked and x["screen"]
        x["status"] = (
            "unqualified locals"
            if blocked
            else ("point pass" if x["screen"] else "screen missed")
        )
        transfer.append(x)
        arms.extend(a)
        reasons.extend(m)
    return {
        "banks": pd.DataFrame(
            row for x in transfer for row in bank_counts(groups, donors, x)
        ),
        "local": pd.DataFrame(local),
        "transfer": pd.DataFrame(transfer),
        "arms": pd.DataFrame(arms),
        "failures": pd.DataFrame(
            reasons,
            columns=[
                "split",
                "source",
                "target",
                "criterion",
                "value",
                "required",
                "threshold",
                "shortfall",
            ],
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = [
        "manifest.json",
        "status.json",
        "interventions.parquet",
        *[f"donor-{l}-clean.json" for l in LANGS],
    ]
    hashes = {k: hashlib.sha256((args.run / k).read_bytes()).hexdigest() for k in files}
    manifest = json.loads((args.run / "manifest.json").read_text())
    status = json.loads((args.run / "status.json").read_text())
    require(
        status["complete"]
        and manifest["seed"] == 93
        and manifest["layer"] == 20
        and status["manifest"]
        == hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
        "Wrong or incomplete Qwen panel",
    )
    donors = {
        lang: donor_mask(
            json.loads((args.run / f"donor-{lang}-clean.json").read_text())
        )
        for lang in LANGS
    }
    outputs = analyze(pd.read_parquet(args.run / "interventions.parquet"), donors)
    args.out.mkdir(parents=True, exist_ok=False)
    for key, frame in outputs.items():
        frame.to_csv(args.out / f"{key}.csv", index=False)
    print(
        pd.concat([outputs["local"], outputs["transfer"]])[
            [
                "split",
                "source",
                "target",
                "clean_pairs",
                "eligible",
                "wins",
                "all_wins",
                "joint",
                "screen",
                "failed",
                "status",
            ]
        ].to_string(index=False)
    )
    (args.out / "status.json").write_text(
        json.dumps(
            {
                "complete": True,
                "inputs": hashes,
                "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "pooled": "descriptive only",
                "split": "indices 0-47 local qualification only, 48-95 local validation and transfer",
                "bootstrap_draws": 5000,
                "qualified": int(outputs["transfer"].qualified.sum()),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
