"""Recount block-20 development edits without importing the experiment.

Read clean choices and answer mappings from the independent component run.
Check every new prompt, paired donor, and pre-cast edit norm against the
archived projections, then intersect both donor languages for all transfers.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LANGS = ("en", "fr", "zh")
QUERIES = ("observer", "mover", "physical", "unrelated")
FIELDS = (
    "render_id",
    "world_id",
    "donor",
    "visible",
    "query",
    "prompt_checksum",
    "language",
    "codes",
    "gold",
    "cf_gold",
    "clean_logits",
)
ARMS = ("opposite", "same", "contrast")
LOCAL = ("identity", "random", "fixed")


def load(folder, name):
    rows = [
        r
        for p in sorted(folder.glob(name + "_[0-9]*.json"))
        for r in json.loads(p.read_text())
    ]
    data = {(r["world_id"], r["visible"], r["query"]): r for r in rows}
    if len(data) != 448 or len(rows) != 448:
        raise ValueError(f"{name}: missing or duplicate records")
    for r in rows:
        scores = r["logits"]
        clean = r["clean_logits"]
        codes = r["codes"]
        if (
            r["arm"] != name
            or len(scores) != len(codes)
            or len(clean) != 3
            or not np.isfinite(scores + clean).all()
            or codes[np.argmax(clean)] != r["clean"]
            or codes[np.argmax(scores)] != r["pred"]
        ):
            raise ValueError(f"{name}: prediction failure")
        r["strict"] = r["pred"] == r["cf_gold"] and scores.count(max(scores)) == 1
        r["stable"] = r["pred"] == r["clean"]
        r["tie"] = scores.count(max(scores)) > 1
    return data


def geometry(state, source, target, arm, donors):
    own = state["dev"][target].numpy()
    other = state["dev"][source].numpy()[donors]
    dx = other[:, ::-1] - own
    if arm == "same":
        dx = other - own
    elif arm == "contrast":
        dx = other[:, ::-1] - other
    elif arm == "identity":
        dx = np.zeros_like(own)
    elif arm == "fixed":
        dx = np.broadcast_to(state["fixed"].numpy(), own.shape)
    lengths = np.linalg.norm(dx, axis=-1).ravel()
    if arm not in ("opposite", "contrast"):
        return lengths, None, None
    signed = state["fixed"].numpy()[None, :] * np.array([[1.0], [-1.0]])
    cosine = (dx * signed).sum(axis=-1).ravel() / (lengths * np.linalg.norm(signed[0]))
    return lengths, cosine.min(), np.median(cosine)


def bootstrap(mask, successes, baseline, clusters):
    # All translation/visibility variants stay in the same reciprocal pair.
    totals = np.bincount(clusters, weights=mask)
    delta = np.bincount(
        clusters, weights=mask * (successes.astype(int) - baseline.astype(int))
    )
    sample = np.random.default_rng(30).choice(28, size=(5000, 28), replace=True)
    n = totals[sample].sum(axis=1)
    values = delta[sample].sum(axis=1)[n > 0] / n[n > 0]
    return np.quantile(values, [0.025, 0.975, 0.95])


def audit(folder, prior, partial=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    vocab = json.loads(
        (
            Path(manifest["model"]["pretrained_model_name_or_path"]) / "tokenizer.json"
        ).read_text()
    )["model"]["vocab"]
    state = torch.load(folder / "coordinates.pt", weights_only=True, map_location="cpu")
    worlds = state["dev_ids"]
    matches = state["matches"]
    if len(set(worlds)) != 56 or any(
        matches[matches[w]] != w or matches[w] == w for w in worlds
    ):
        raise ValueError("Invalid reciprocal pairing")
    if any(
        len(set(ids)) != 64 or set(worlds) & set(ids)
        for ids in state["fit_ids"].values()
    ):
        raise ValueError("Invalid fit panel")
    fits = np.concatenate([state["fit"][l].double().numpy() for l in LANGS])
    np.testing.assert_allclose(
        state["fixed"].numpy(), (fits[:, 1] - fits[:, 0]).mean(axis=0), rtol=1e-6
    )
    # Descriptive readout fixed by the fit midpoint, with no development threshold search.
    midpoint = fits.mean(axis=(0, 1))
    readout = {}
    for l in LANGS:
        z = (state["dev"][l].numpy() - midpoint) @ state["fixed"].numpy()
        readout[l] = int((z[:, 0] < 0).sum() + (z[:, 1] > 0).sum())
    donors = [worlds.index(matches[w]) for w in worlds]
    keys = list(product(worlds, [False, True]))
    _, clusters = np.unique([min(w, matches[w]) for w, v in keys], return_inverse=True)
    clean = {l: load(prior / l, "identity") for l in LANGS}
    donor_ok = {}
    for l, data in clean.items():
        for w, v, q in product(worlds, [False, True], QUERIES):
            r = data[w, v, q]
            if (
                r["language"] != l
                or r["logits"] != r["clean_logits"]
                or r["donor"] != matches[w]
                or r["cf_gold"] != data[w, not v, q]["gold"]
                or (q == "observer") != (r["gold"] != r["cf_gold"])
                or set(r["codes"]) & set(data[matches[w], v, q]["codes"])
                or any(
                    r[k] != clean["en"][w, v, q][k]
                    for k in ("codes", "gold", "cf_gold", "donor")
                )
            ):
                raise ValueError("Invalid translated reference")
        donor_ok[l] = np.array(
            [
                all(
                    data[matches[w], b, "observer"]["clean"]
                    == data[matches[w], b, "observer"]["gold"]
                    for b in (True, False)
                )
                for w, v in keys
            ]
        )
    reports = pd.read_csv(folder / "summary.csv").set_index(["source", "target", "arm"])
    ordered = [(l, l, a) for l in LANGS for a in (*LOCAL, *ARMS)] + [
        (s, t, a) for s, t, a in product(LANGS, LANGS, ARMS) if s != t
    ]
    if set(ordered) != set(map(tuple, manifest["inputs"]["plan"])) or (
        not partial and set(reports.index) != set(ordered)
    ):
        raise ValueError("Missing or unexpected cells")
    result = []
    local = {}
    known_sign = {}
    for s, t, a in ordered:
        if (s, t, a) not in reports.index or (t, t, "random") not in reports.index:
            continue
        name = f"{s}-{t}-{a}"
        data = load(folder / "predictions", name)
        if any(r[k] != clean[t][idx][k] for idx, r in data.items() for k in FIELDS):
            raise ValueError(f"Unmatched prompts or donors in {name}")
        lengths, cos_min, cos_median = geometry(state, s, t, a, donors)
        qs = {q: [data[w, v, q] for w, v in keys] for q in QUERIES}
        for records in qs.values():
            np.testing.assert_allclose(
                [r["patch_norm"] for r in records], lengths, rtol=2e-6, atol=1e-5
            )
        obs = qs["observer"]
        if [r["donor_ok"] for r in obs] != donor_ok[s].tolist():
            raise ValueError("Donor eligibility disagrees")
        recipient = np.array([r["clean"] == r["gold"] for r in obs])
        mask = recipient & donor_ok[s] & donor_ok[t]
        both = mask & recipient.reshape(-1, 2).all(axis=1).repeat(2)
        strict = np.array([r["strict"] for r in obs])
        stable = np.array([r["stable"] for r in obs])
        protected = np.array([[r["stable"] for r in qs[q]] for q in QUERIES[1:]])
        selective = strict & protected.all(axis=0)
        pred = np.array([r["pred"] for r in obs])
        if a == "fixed":
            known_sign[t] = pred
        if s == t:
            local[t, a] = (strict, stable, selective)
        within, within_stable, within_selective = local[t, a]
        x, y = (within_stable, stable) if a == "same" else (within, strict)
        lo, hi, upper = bootstrap(mask, x, y, clusters)
        sham_lo = sham_strict = None
        if a in ("opposite", "fixed", "contrast"):
            sham = max(
                (local[t, k][0] for k in ("identity", "random")),
                key=lambda z: z[mask].sum(),
            )
            sham_lo, _, _ = bootstrap(mask, strict, sham, clusters)
            sham_strict = sham[mask].sum()
        trial = reports.loc[s, t, a]
        if (
            trial["strict"] != strict[recipient & donor_ok[s]].sum()
            or trial["eligible"] != (recipient & donor_ok[s]).sum()
            or trial["selective"] != selective[recipient & donor_ok[s]].sum()
            or trial["observer_stable"] != stable.sum()
        ):
            raise ValueError(f"Unpaired counts disagree in {name}")
        copy = sum(
            r["top"]
            == vocab[
                clean[s][matches[w], v if a == "same" else not v, "observer"]["gold"]
            ]
            for (w, v), r in zip(keys, obs, strict=True)
        )
        if a in ("opposite", "contrast") and copy != trial["donor_copy"]:
            raise ValueError("Donor copy count disagrees")
        margins = []
        for r in obs:
            cf, base = (r["codes"].index(r[k]) for k in ("cf_gold", "gold"))
            margins.append(
                (r["logits"][cf] - r["logits"][base])
                - (r["clean_logits"][cf] - r["clean_logits"][base])
            )
        np.testing.assert_allclose(margins, [r["margin_shift"] for r in obs])
        info = {
            "source": s,
            "target": t,
            "arm": a,
            "n": len(obs),
            "eligible": mask.sum(),
            "strict": strict[mask].sum(),
            "iia": strict[mask].mean(),
            "ties": sum(r["tie"] for r, ok in zip(obs, mask, strict=True) if ok),
            "within_strict": within[mask].sum(),
            "selective": selective[mask].sum(),
            "within_selective": within_selective[mask].sum(),
            "excluded_recipient": (~recipient).sum(),
            "excluded_local_donor": (recipient & ~donor_ok[t]).sum(),
            "excluded_translated_donor": (recipient & donor_ok[t] & ~donor_ok[s]).sum(),
            "both_recipient_n": both.sum(),
            "both_recipient_strict": strict[both].sum(),
            "all_strict": strict.sum(),
            "all_switches": (strict & ~stable).sum(),
            "observer_stable": stable.sum(),
            "eligible_stable": stable[mask].sum(),
            "copy": copy if a in ARMS else None,
            "mean_norm": lengths.mean(),
            "min_fixed_cosine": cos_min,
            "median_fixed_cosine": cos_median,
            "target_readout_correct": readout[t],
            "eligible_margin_shift": np.mean(np.array(margins)[mask]),
            "outside": np.mean([max(0.0, 1 - sum(r["probabilities"])) for r in obs]),
            "all_agree_fixed": (known_sign[t] == pred).sum()
            if a in ARMS and t in known_sign
            else None,
            "eligible_agree_fixed": ((known_sign[t] == pred) & mask).sum()
            if a in ARMS and t in known_sign
            else None,
            "clusters": len(set(clusters)),
            "gap_metric": "stability" if a == "same" else "strict",
            "gap": x[mask].mean() - y[mask].mean(),
            "lo": lo,
            "hi": hi,
            "upper95": upper,
            "sham_strict": sham_strict,
            "sham_gain_lo": sham_lo,
        }
        for i, k in enumerate(("missed", "seen")):
            sub = mask & (np.arange(len(obs)) % 2 == i)
            info[k + "_n"] = sub.sum()
            info[k + "_strict"] = strict[sub].sum()
        for q, p in zip(QUERIES[1:], protected, strict=True):
            info[q + "_stable"] = p.sum()
            info[q + "_correct"] = sum(r["pred"] == r["gold"] for r in qs[q])
            if p.sum() != trial[q + "_stable"]:
                raise ValueError(f"Control failures in {name}")
        result.append(info)
    out = pd.DataFrame(result)
    if not partial:
        gaps = pd.read_csv(folder / "gaps.csv")
        keys = ["source", "target", "arm"]
        paired = out[out.source != out.target].set_index(keys).sort_index()
        archive = gaps[gaps.metric != "selective"].set_index(keys).sort_index()
        if not paired.index.equals(archive.index):
            raise ValueError("Missing gap")
        for field in ("gap", "lo", "hi", "upper95"):
            np.testing.assert_allclose(paired[field], archive[field], atol=1e-12)
        np.testing.assert_array_equal(paired.eligible, archive.n)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/common-donor"))
    parser.add_argument("--prior", type=Path, default=Path("runs/components"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/evidence/dec31/qwen-audit.csv")
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Check available cells without publishing",
    )
    args = parser.parse_args()
    table = audit(args.run, args.prior, args.partial)
    print(table.to_string(index=False))
    if not args.partial:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(table.to_csv(index=False))
