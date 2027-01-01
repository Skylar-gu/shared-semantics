"""Metrics for checking historical belief experiments independently of model code."""

import numpy as np
import pandas as pd


def paired_flags(frame, keys, condition, correct):
    """Require both variants exactly once, preserving input order and index."""
    if not frame.index.is_unique or frame[keys + [condition]].isna().any().any():
        raise ValueError("Invalid pair identifiers")
    if set(frame[condition]) != {False, True}:
        raise ValueError("Expected binary conditions")
    groups = frame.groupby(keys)
    if not groups.size().eq(2).all() or not groups[condition].nunique().eq(2).all():
        raise ValueError("Missing or repeated variant")
    return groups[correct].transform("all")


def verify_binary(frame, labels):
    """Use raw scores to recover strict correctness and archived first-choice ties."""
    logits = np.stack(frame.logits)
    if (
        logits.shape != (len(frame), 2)
        or not np.isfinite(logits).all()
        or len(set(labels)) != 2
    ):
        raise ValueError("Invalid binary scores")
    idx = np.argmax(logits, axis=1)
    prediction = np.asarray(labels)[idx]
    margin = (logits[:, 0] - logits[:, 1]) * np.where(frame.gold.eq(labels[0]), 1, -1)
    if (
        not frame.gold.isin(labels).all()
        or not frame.pred.eq(prediction).all()
        or not frame.correct.eq(prediction == frame.gold).all()
        or not frame.margin.eq(margin).all()
    ):
        raise ValueError("Label, prediction or margin mismatch")
    return idx


def compare_swap(data, draws=5000):
    """Estimate paired minus random advantage with linked world resampling."""
    keys = ["world_id", "last", "query"]
    if not np.isfinite(data[["margin", "paired", "random"]].to_numpy()).all():
        raise ValueError("Missing swap scores")
    if not data.groupby(keys).gold.nunique().eq(2).all():
        raise ValueError("Swap requires changed answers")
    d = data.assign(strict=data.margin > 0)
    old = paired_flags(d, keys, "visible", "correct")
    strict = paired_flags(d, keys, "visible", "strict")
    worlds, index = np.unique(data.world_id, return_inverse=True)
    weights = np.random.default_rng(31).multinomial(
        len(worlds), np.full(len(worlds), 1 / len(worlds)), draws
    )
    results = []
    for rule, mask in [
        ("historical", old),
        ("strict", strict),
        ("all", np.ones(len(d), bool)),
        ("clean_strict", d.strict),
    ]:
        row = {"rule": rule, "worlds": len(worlds), "n": int(mask.sum())}
        diff = np.zeros(len(d), int)
        for k, sign in [("paired", 1), ("random", -1)]:
            hit = mask & (d[k] < 0)
            row[k] = int(hit.sum())
            row[k + "_ties"] = int((mask & d[k].eq(0)).sum())
            row[k + "_strict_changes"] = int((hit & d.strict).sum())
            diff += sign * hit.to_numpy(dtype=int)
        den = np.bincount(index, weights=mask)
        total = weights @ den
        resampled = (weights @ np.bincount(index, weights=diff))[total > 0] / total[
            total > 0
        ]
        row["represented_worlds"] = int((den > 0).sum())
        row["gap"] = diff.sum() / den.sum() if den.sum() else np.nan
        row["lo"], row["hi"] = (
            np.quantile(resampled, [0.025, 0.975])
            if (den > 0).sum() > 1
            else [np.nan, np.nan]
        )
        results.append(row)
    return results


def rival_rules(frame):
    """Reconstruct assignment and non-person-specific shortcuts in a two-box world."""
    if (
        not frame["query"].isin(["A", "B"]).all()
        or not frame.order.isin(["AB", "BA"]).all()
        or not frame.access.isin(["00", "01", "10", "11"]).all()
        or not frame.destination.isin([0, 1]).all()
    ):
        raise ValueError("Bad witness panel")
    a, b = frame.access.str[0].eq("1"), frame.access.str[1].eq("1")
    dst = frame.destination

    def answer(seen):
        return np.where(seen, dst, 1 - dst)

    return {
        "belief": answer(np.where(frame["query"].eq("A"), a, b)),
        "reality": dst.to_numpy(),
        "other": answer(np.where(frame["query"].eq("A"), b, a)),
        "last": answer(np.where(frame.order.eq("AB"), b, a)),
        "any": answer(a | b),
        "both": answer(a & b),
    }


def role_scores(frame, labels):
    rules = rival_rules(frame)
    gold = rules["belief"]
    if not frame.gold.eq(np.asarray(labels)[gold]).all():
        raise ValueError("Wrong perspective")
    pred = verify_binary(frame, labels)
    ties = frame.margin.eq(0).to_numpy()
    rows = []
    for name, rival in rules.items():
        differs = rival != gold
        for split, mask in [
            ("all", np.ones(len(gold), bool)),
            ("disagreement", differs),
            ("neither", frame.access.eq("00").to_numpy()),
        ]:
            if mask.any():
                rows.append(
                    {
                        "rule": name,
                        "subset": split,
                        "n": int(mask.sum()),
                        "ties": int(ties[mask].sum()),
                        "belief_strict": int((mask & ~ties & (pred == gold)).sum()),
                        "rule_strict": int((mask & ~ties & (pred == rival)).sum()),
                        "rule_forced": int((mask & (pred == rival)).sum()),
                        "rule_matches_gold": int((mask & ~differs).sum()),
                    }
                )
    return rows


def crossfit_center(scores, worlds, fold):
    """Subtract the held-out language score mean of the complementary fold."""
    s = np.asarray(scores, dtype=float)
    f = np.asarray(fold)
    if (
        set(f) != {0, 1}
        or not np.isfinite(s).all()
        or not pd.DataFrame({"world": worlds, "fold": f})
        .groupby("world")
        .fold.nunique()
        .eq(1)
        .all()
    ):
        raise ValueError("Invalid or overlapping calibration folds")
    return np.where(f == 0, s - s[f == 1].mean(), s - s[f == 0].mean())


def paired_geometry(states, mover_first):
    """Use the same histories and both access conditions for each contrast."""
    x = np.asarray(states, dtype=float)
    mask = np.asarray(mover_first)
    if (
        x.ndim != 3
        or x.shape[:2] != (len(mask), 2)
        or mask.dtype != bool
        or mask.sum() * 2 != len(mask)
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "Expected balanced mention order and complete visibility pairs"
        )
    return {
        "visibility": (x[:, 1] - x[:, 0]).mean(0),
        "mover_first": x[mask].mean((0, 1)) - x[~mask].mean((0, 1)),
    }


def linked_overlap(qualification, challenge, require_fresh=False):
    """Count actual overlap and reciprocal world pairs. Reject leakage on fresh runs."""
    keys = ["world_id", "prompt_checksum"]
    for frame in [qualification, challenge]:
        if (
            frame.empty
            or frame[keys].isna().any().any()
            or frame.prompt_checksum.duplicated().any()
        ):
            raise ValueError("Missing or repeated prompts")
    links = challenge[["world_id", "donor"]].drop_duplicates()
    partner = dict(zip(links.world_id, links.donor, strict=True))
    if len(links) != len(partner) or any(
        u == v or partner.get(v) != u for u, v in partner.items()
    ):
        raise ValueError("Expected distinct reciprocal donors")
    overlap = set(qualification.world_id) & set(partner)
    repeated = challenge.prompt_checksum.isin(qualification.prompt_checksum).sum()
    if require_fresh and (overlap or repeated):
        raise ValueError("Qualification and challenge overlap")
    return {
        "worlds": len(partner),
        "clusters": len(partner) // 2,
        "worlds_reused": len(overlap),
        "prompts": len(challenge),
        "prompts_reused": int(repeated),
    }
