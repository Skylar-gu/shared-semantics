"""Audit reciprocal-donor experiments from raw predictions, independent of training."""

import json

import numpy as np

ARMS = ("trained", "full", "mean", "random", "reverse")
CONTROLS = ("physical", "mover", "unrelated")
MATCH = ("render_id", "gold", "cf_gold", "donor", "donor_ok", "clean")


def load_arms(folder):
    arms = {}
    for name in ARMS:
        records = {}
        for path in sorted(folder.glob(name + "_[0-9]*.json")):
            for r in json.loads(path.read_text()):
                key = (r["world_id"], r["visible"], r["query"])
                if key in records or type(r["visible"]) is not bool:
                    raise ValueError(f"{name} duplicate or malformed key {key}")
                records[key] = r
        if not records:
            raise ValueError(f"Missing arm {name}")
        arms[name] = records
    return arms


def validate(arms):
    primary = arms["trained"]
    worlds = sorted({w for w, _, _ in primary})
    partner = {w: primary[w, False, "observer"]["donor"] for w in worlds}
    for w, d in partner.items():
        if w == d or partner.get(d) != w:
            raise ValueError("Donor assignment must be reciprocal")
    for name, rows in arms.items():
        queries = {q for _, _, q in rows}
        if name == "trained" and queries != {"observer", *CONTROLS}:
            raise ValueError("Trained arm must contain all four questions")
        if not {"observer", "unrelated"} <= queries <= {"observer", *CONTROLS}:
            raise ValueError(f"Unexpected queries for {name}")
        expected = {(w, v, q) for w in worlds for v in (False, True) for q in queries}
        if rows.keys() != expected or len(
            {r["render_id"] for r in rows.values()}
        ) != len(rows):
            raise ValueError(f"Incomplete or duplicated {name} panel")
        for (w, v, q), row in rows.items():
            ref = primary[w, v, q]
            if any(row[k] != ref[k] for k in MATCH):
                raise ValueError(f"Unmatched {name} arm")
            if row["cf_gold"] != primary[w, not v, q]["gold"] or (q == "observer") != (
                row["gold"] != row["cf_gold"]
            ):
                raise ValueError("Invalid counterfactual gold")
            donor_rows = [primary[partner[w], x, "observer"] for x in (False, True)]
            if row["donor"] != partner[w] or row["donor_ok"] != all(
                d["clean"] == d["gold"] for d in donor_rows
            ):
                raise ValueError("Inconsistent donor or donor eligibility")
    return partner


class Bootstrap:
    """One draw matrix per language, preserving donor pairs and visibility directions."""

    def __init__(self, partner, draws, seed):
        pairs = sorted({min(w, d) for w, d in partner.items()})
        self.index = {w: pairs.index(min(w, d)) for w, d in partner.items()}
        n = len(pairs)
        self.weights = np.random.default_rng(seed).multinomial(
            n, np.full(n, 1 / n), size=draws
        )

    def estimate(self, rows, measure):
        n = self.weights.shape[1]
        counts = np.zeros((n, 2), dtype=np.int64)
        for row in rows:
            counts[self.index[row["world_id"]]] += [measure(row), 1]
        total, size = map(int, counts.sum(0))
        clusters = int((counts[:, 1] > 0).sum())
        samples = self.weights @ counts
        num, den = samples[samples[:, 1] > 0].T
        return {
            "sum": total,
            "n": size,
            "clusters": clusters,
            "rate": total / size if size else None,
            "ci95": np.quantile(num / den, [0.025, 0.975]).tolist()
            if clusters >= 2 and len(den)
            else None,
            "valid_draws": len(den),
        }


def hit(r):
    return r["pred"] == r["cf_gold"]


def stable(r):
    return r["pred"] == r["clean"]


def correct(r):
    return r["clean"] == r["gold"]


def targets(rows, estimate, measure):
    all_obs = [r for r in rows if r["query"] == "observer"]
    eligible = [r for r in all_obs if correct(r) and r["donor_ok"]]
    return {
        "all": estimate(all_obs, measure),
        "eligible": estimate(eligible, measure),
        "unseen_to_seen": estimate([r for r in eligible if not r["visible"]], measure),
        "seen_to_unseen": estimate([r for r in eligible if r["visible"]], measure),
    }


def controls(rows, estimate):
    clean_ok = [r for r in rows if correct(r)]
    clean_error = [r for r in rows if not correct(r)]
    return {
        "stability": estimate(rows, stable),
        "accuracy": estimate(rows, hit),
        "correct_to_wrong": estimate(clean_ok, lambda r: not hit(r)),
        "wrong_to_correct": estimate(clean_error, hit),
        "wrong_to_other_wrong": sum(not hit(r) and not stable(r) for r in clean_error),
        "eligible_stability": estimate([r for r in clean_ok if r["donor_ok"]], stable),
    }


def summarize(folder, draws=5000, seed=30):
    arms = load_arms(folder)
    partner = validate(arms)
    bootstrap = Bootstrap(partner, draws, seed)
    estimate = bootstrap.estimate
    report = {"worlds": len(partner), "donor_pairs": len(partner) // 2, "arms": {}}
    trained = arms["trained"]
    for name, indexed in arms.items():
        rows = list(indexed.values())
        subsets = {q: [r for r in rows if r["query"] == q] for q in CONTROLS}
        subsets["pooled"] = [r for r in rows if r["query"] != "observer"]
        obs = [r for r in rows if r["query"] == "observer"]
        report["arms"][name] = {
            "observer": targets(rows, estimate, hit),
            "controls": {
                q: controls(group, estimate) for q, group in subsets.items() if group
            },
            "mean_target_norm": np.mean([r["patch_norm"] for r in obs]),
            "mean_target_margin_shift": np.mean([r["margin_shift"] for r in obs]),
            "max_abs_target_norm_diff_vs_trained": max(
                abs(r["patch_norm"] - trained[w, v, q]["patch_norm"])
                for (w, v, q), r in indexed.items()
                if q == "observer"
            ),
        }
        if name == "trained":
            report["clean"] = {
                "observer_correct": sum(map(correct, obs)),
                "both_correct_worlds": sum(
                    all(correct(trained[w, v, "observer"]) for v in [True, False])
                    for w in partner
                ),
                "donor_failures": sum(not r["donor_ok"] for r in obs),
                "recipient_only_failures": sum(
                    r["donor_ok"] and not correct(r) for r in obs
                ),
            }
            continue

        def primary(r):
            return trained[r["world_id"], r["visible"], r["query"]]

        report["trained_minus_" + name] = {
            "observer": targets(rows, estimate, lambda r: hit(primary(r)) - hit(r)),
            "stability": {
                q: estimate(group, lambda r: stable(primary(r)) - stable(r))
                for q, group in subsets.items()
                if group
            },
            "unrelated_accuracy": estimate(
                subsets["unrelated"], lambda r: hit(primary(r)) - hit(r)
            ),
        }
    return report
