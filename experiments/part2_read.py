"""Fit English and local readouts at the two Part 2 token positions on CPU.

A is the first nonmover in the opening sentence. B is the second. At story
end use each story once, from its A completion. At query end fit on both
questions and report pooled scores plus an A subset. The A_matched rows
fit on A alone at query end to hold the training examples fixed across sites.
The readout sees only the hidden vector at the designated token. The
derived role, access and belief columns are used solely to label and group.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.kernel_ridge import KernelRidge
from threadpoolctl import threadpool_limits

from experiments import part2_stories as stories
from shared_computation.probes import kernel

LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
PANEL = ["world_id", "role", "last", "a_visible"]
SEED = 30


def recode(row):
    main, other, mover = row["agents"]
    a, b = [person for person in row["opening"] if person != mover]
    if {a, b} != {main, other} or row["query"] not in ("observer", "other"):
        raise ValueError("Invalid observer roles")
    question = main if row["query"] == "observer" else other
    role = "A" if question == a else "B"
    access = row["visible"] if question == main else not row["visible"]
    belief = row[row["query"]]
    if belief != (row["physical"] if access else 1 - row["physical"]):
        raise ValueError("Inconsistent witness belief")
    return {
        "role": role,
        "a_visible": access if role == "A" else not access,
        "access": access,
        "belief": belief,
        "asked_a": role == "A",
    }


def metadata(records, split):
    """Match IDs and annotations against a fresh deterministic generation."""
    if split not in ("fit", "localize"):
        raise ValueError("Unsupported split")
    expected = {
        r["render_id"]: r
        for r in stories.prompts(stories.episodes(split))
        if r["query"] in ("observer", "other")
    }
    rows = []
    for row in records:
        ref = expected.pop(row["render_id"], None)
        if ref is None or any(
            row.get(k) != ref[k]
            for k in (
                "world_id",
                "split",
                "language",
                "query",
                "story",
                "text",
                "gold",
                "visible",
                "last",
            )
        ):
            raise ValueError("Wrong, missing or duplicated prompt")
        item = {**ref, **recode(ref)}
        if "positions" in row and "tokens" in row:
            item["query_tokens"] = row["tokens"]
            item["story_tokens"] = row["tokens"] + row["positions"]["end"][0] + 1
        rows.append(item)
    if expected:
        raise ValueError("Incomplete panel")
    return pd.DataFrame(rows)


def load(path):
    tables, features = [], []
    for split in ("fit", "localize"):
        bundle = torch.load(
            path / f"{split}-read.pt", map_location="cpu", weights_only=True
        )
        table = metadata(bundle["records"], split)
        x = bundle["features"]
        if (
            list(bundle["layers"]) != LAYERS
            or x.dtype != torch.bfloat16
            or x.ndim != 4
            or tuple(x.shape[:3]) != (len(table), len(LAYERS), 2)
            or not torch.isfinite(x).all()
        ):
            raise ValueError("Incompatible readout activations")
        tables.append(table)
        features.append(x)
    return pd.concat(tables, ignore_index=True), torch.cat(features)


def metrics(y, pred):
    """Rows sorted by world, role, last predicate and A's access status."""
    if y.shape != pred.shape or y.ndim != 1 or len(y) not in (384, 768):
        raise ValueError("Incomplete evaluation")
    ok = (y == pred).reshape(96, -1, 2, 2)
    truth = y.reshape(ok.shape)
    pairs = ok.all(-1)
    return {
        "n": ok.size,
        "n_correct": int(ok.sum()),
        "accuracy": ok.mean(),
        "balanced_accuracy": np.mean([(pred[y == c] == c).mean() for c in [0, 1]]),
        "n_pairs": pairs.size,
        "n_changed": int((truth[..., 0] != truth[..., 1]).sum()),
        "n_both_correct": int(pairs.sum()),
        "both_correct": pairs.mean(),
        "n_last_negative": int(pairs[:, :, 0].sum()),
        "n_last_positive": int(pairs[:, :, 1].sum()),
        "n_role_worlds": len(y) // 4,
        "n_both_orders": int(pairs.all(-1).sum()),
        "n_worlds": 96,
        "n_all_correct": int(ok.all((1, 2, 3)).sum()),
    }


def _source_scores(x, rows, labels, source, site, indices, position):
    outputs = []
    truth = rows[labels].to_numpy(dtype=np.int64)
    text = rows["story" if site == "story" else "text"]
    fit = rows.index[(rows.split == "fit") & (rows.language == source)].to_numpy()
    if not (truth[fit].sum(0) * 2 == len(fit)).all():
        raise ValueError("Unbalanced fit")
    panels = []
    for target in stories.NAMES if source == "en" else [source]:
        test = rows[(rows.split == "localize") & (rows.language == target)]
        if site == "query" and "asked_a" in labels:
            panels.append((target, "both", test.index.to_numpy()))
        scope = "A_matched" if site == "query" and "asked_a" not in labels else "A"
        panels.append((target, scope, test[test.role == "A"].index.to_numpy()))
    y = np.eye(2)[truth[fit]].reshape(len(fit), -1)
    rng = np.random.default_rng(SEED)
    targets = np.hstack([y, y[rng.permutation(len(fit))]])

    def log(pred, method, layer=-1):
        for target, scope, idx in panels:
            for j, label in enumerate(labels):
                if label == "asked_a" and scope == "A":
                    continue
                outputs.append(
                    {
                        "source": source,
                        "target": target,
                        "site": site,
                        "scope": scope,
                        "label": label,
                        "layer": layer,
                        "method": method,
                        "n_fit": len(fit),
                        "seed": SEED,
                        **metrics(truth[idx, j], pred[idx, j]),
                    }
                )

    def solve(features, method, layer=-1):
        gram = kernel(features, fit)
        reg = KernelRidge(kernel="precomputed", alpha=0.1).fit(gram[fit], targets)
        pred = reg.predict(gram).reshape(len(rows), 2, len(labels), 2).argmax(-1)
        log(pred[:, 0], method, layer)
        if method == "activation":
            log(pred[:, 1], "shuffled", layer)

    log(np.zeros_like(truth), "majority")
    solve(text.str.len().to_numpy(dtype=float)[:, None], "character_length")
    if site + "_tokens" in rows:
        solve(rows[site + "_tokens"].to_numpy(dtype=float)[:, None], "token_length")
    for analyzer in ["char", "word"]:
        vectorizer = CountVectorizer(
            analyzer=analyzer,
            token_pattern=r"[一-鿿]|[A-Za-zÀ-ÿ]+" if analyzer == "word" else None,
        )
        vectorizer.fit(text.iloc[fit])
        solve(
            vectorizer.transform(text).toarray().astype(float),
            "bag_of_" + analyzer,
        )
    for i, layer in enumerate(LAYERS):
        solve(x[indices, i, position].double().numpy(), "activation", layer)
    return outputs


def evaluate(table, x):
    outputs = []
    for position, site, labels in [
        (0, "story", ["access", "belief", "last"]),
        (1, "query", ["access", "belief", "asked_a"]),
        (1, "query", ["access", "belief"]),
    ]:
        subset = table if "asked_a" in labels else table[table.role == "A"]
        # The same row ordering is used for every layer and every baseline.
        rows = subset.sort_values(["split", "language", *PANEL])
        indices = rows.index.to_numpy(copy=True)
        rows = rows.reset_index(drop=True)
        for source in stories.NAMES:
            outputs.extend(
                _source_scores(x, rows, labels, source, site, indices, position)
            )
    return pd.DataFrame(outputs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, nargs="?", default=Path("runs/part2-15t"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/evidence/part2/readouts.csv")
    )
    args = parser.parse_args()
    table, x = load(args.run)
    result = evaluate(table, x)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"{len(result)} probe scores saved in {args.out}")
    d = result[
        (result.source == "en") & (result.method == "activation") & (result.layer == 15)
    ]
    print(
        d[
            [
                "target",
                "site",
                "scope",
                "label",
                "n_correct",
                "n",
                "n_both_correct",
                "n_pairs",
                "n_both_orders",
                "n_role_worlds",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
