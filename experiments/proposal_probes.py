"""Frozen English pre-question decoders for the collaborator's two-box episodes."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.kernel_ridge import KernelRidge
from threadpoolctl import threadpool_limits

from shared_computation.probes import LANGUAGES, kernel, scores

LABELS = ("observer", "physical", "visible", "object", "mover")
FORMATS = ["language", "template"]


def validate(table):
    required = {
        "render_id",
        "world_id",
        "split",
        "text",
        "agents",
        "tokens",
        *FORMATS,
        *LABELS,
    }
    if not required.issubset(table) or table[list(required)].isna().any().any():
        raise ValueError("Incomplete activation metadata")
    if set(table.split) != {"fit", "dev"} or not table.render_id.is_unique:
        raise ValueError("Unexpected split or duplicate render")
    if (
        not table.text.map(lambda s: isinstance(s, str) and bool(s.strip())).all()
        or not (table.tokens > 0).all()
    ):
        raise ValueError("Missing story text or length")
    if not pd.api.types.is_bool_dtype(table.visible):
        raise ValueError("Visibility must be Boolean")
    for field in ("physical", "observer", "mover", "object"):
        if not table[field].isin(range(4 if field == "object" else 2)).all():
            raise ValueError(f"Invalid {field}")
    if not np.array_equal(
        table.observer, np.where(table.visible, table.physical, 1 - table.physical)
    ):
        raise ValueError("Belief inconsistent with destination and visibility")
    fit = table[table.split == "fit"]
    dev = table[table.split == "dev"]
    if set(zip(fit.language, fit.template, strict=True)) != {("en", "explicit")}:
        raise ValueError("Only explicit English can be used to fit")
    if set(fit.world_id) & set(dev.world_id) or set(fit.text) & set(dev.text):
        raise ValueError("Fit/development overlap")
    expected = set(product(LANGUAGES, ("explicit",)))
    formats = set(zip(dev.language, dev.template, strict=True))
    if formats not in (expected, expected | set(product(LANGUAGES, ("paraphrase",)))):
        raise ValueError("Incomplete language/template panel")
    people = {}
    for split, group in table.groupby("split"):
        people[split] = {agent for agents in group.agents for agent in agents}
        if len(people[split]) != 4:
            raise ValueError("Expected four agent identities per split")
    if people["fit"] & people["dev"]:
        raise ValueError("Agent leakage between splits")
    # Each world fixes identity, role, direction and object across all renderings.
    meta = table.assign(pair=table.agents.map(tuple))
    fixed = ["pair", "mover", "physical", "object"]
    if (meta.groupby("world_id")[fixed].nunique() != 1).any().any():
        raise ValueError("World identity differs across renderings")
    for (split, lang, template), g in meta.groupby(["split", *FORMATS]):
        pairs = g.groupby("world_id")
        if (
            len(g) != 192
            or len(pairs) != 96
            or not pairs.visible.nunique().eq(2).all()
            or not pairs.text.nunique().eq(2).all()
        ):
            raise ValueError(f"Missing visibility pairs in {split}/{lang}/{template}")
        cells = {
            (frozenset(r.pair), r.mover, r.physical, r.object) for r in g.itertuples()
        }
        expected_cells = set(
            product(
                map(frozenset, combinations(people[split], 2)),
                range(2),
                range(2),
                range(4),
            )
        )
        if cells != expected_cells:
            raise ValueError("Unbalanced agent, mover, direction or object cells")
        if split == "dev" and set(g.world_id) != set(dev.world_id):
            raise ValueError("Development worlds do not align across renderings")


def load(run):
    records, chunks = [], []
    layers = None
    for p in sorted((run / "activations").glob("*.pt")):
        shard = torch.load(p, map_location="cpu", weights_only=True)
        x = shard["features"]
        current = list(shard["layers"])
        if (
            x.ndim != 3
            or x.dtype != torch.bfloat16
            or not all(x.shape)
            or x.shape[:2] != (len(shard["records"]), len(current))
            or current != list(range(current[0], current[0] + len(current)))
            or (
                layers is not None
                and (current != layers or x.shape[2] != chunks[0].shape[2])
            )
        ):
            raise ValueError(f"Inconsistent feature layout in {p}")
        layers = current
        records.extend(shard["records"])
        chunks.append(x)
    if not chunks:
        raise ValueError("No activation shards")
    return pd.DataFrame(records), torch.cat(chunks), layers


def evaluate(table, features, layers, seed=30):
    validate(table)
    table = table.reset_index(drop=True)
    if features.ndim != 3 or features.shape[:2] != (len(table), len(layers)):
        raise ValueError("Activation dimensions do not match metadata")
    order = ["world_id", "visible"]
    fit = table[table.split == "fit"].sort_values(order).index.to_numpy()
    groups = {
        key: g.sort_values(order).index.to_numpy()
        for key, g in table[table.split == "dev"].groupby(FORMATS)
    }
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(fit))
    labels = table[list(LABELS)].to_numpy(dtype=np.int64)
    # All classes are exactly balanced. One ridge solve with multiple right
    # hand sides is equivalent to independent one-hot fits per label.
    widths = labels[fit].max(0) + 1
    y = np.hstack(
        [np.eye(k)[column] for k, column in zip(widths, labels[fit].T, strict=True)]
    )
    records = []

    def log(j, pred, method, layer=-1):
        for (target, template), idx in groups.items():
            truth = labels[idx, j]
            correct = (truth == pred[idx]).reshape(-1, 2)
            records.append(
                {
                    "source": "en",
                    "target": target,
                    "template": template,
                    "layer": layer,
                    "label": LABELS[j],
                    "method": method,
                    "seed": seed,
                    "n_fit": len(fit),
                    **scores(truth, pred[idx]),
                    "n_changed": int((truth[::2] != truth[1::2]).sum()),
                    "n_both_correct": int(correct.all(1).sum()),
                }
            )

    def fit_probe(x, method, layer=-1):
        gram = kernel(x, fit)
        shuffled = method == "activation"
        targets = np.hstack([y, y[perm]]) if shuffled else y
        decoder = KernelRidge(kernel="precomputed", alpha=0.1)
        decoder.fit(gram[fit], targets)
        result = decoder.predict(gram)
        for k, name in enumerate((method, "shuffled") if shuffled else (method,)):
            start = k * y.shape[1]
            for j, width in enumerate(widths):
                log(j, result[:, start : start + width].argmax(1), name, layer)
                start += width

    for j in range(len(LABELS)):
        log(j, np.full(len(table), np.bincount(labels[fit, j]).argmax()), "majority")
    log(LABELS.index("observer"), table.physical.to_numpy(), "recency")
    fit_probe(table[["tokens"]].to_numpy(dtype=float), "length")
    for name, options in [
        ("bag_of_characters", {"analyzer": "char"}),
        ("bag_of_words", {"token_pattern": r"[\u3400-\u9fff]|[^\W\d_\u3400-\u9fff]+"}),
    ]:
        counts = CountVectorizer(dtype=np.float64, **options).fit(table.text.iloc[fit])
        fit_probe(counts.transform(table.text).toarray(), name)
    for i, layer in enumerate(layers):
        x = features[:, i].double().numpy()
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite activation in layer {layer}")
        fit_probe(x, "activation", layer)
        fit_probe(x @ rng.standard_normal((x.shape[1], 16)), "random_projection", layer)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=30)
    args = parser.parse_args()
    output = args.run / "probe_metrics.parquet"
    summary = args.run / "probe_table.csv"
    for path in (output, summary):
        if path.exists():
            raise FileExistsError(path)
    with threadpool_limits(limits=2):
        metrics = evaluate(*load(args.run), seed=args.seed)
    table = metrics.pivot(
        index=["template", "method", "layer", "label", "n_worlds", "n_changed"],
        columns="target",
        values=["balanced_accuracy", "both_correct", "n_both_correct"],
    )
    table.columns = [f"{target}_{metric}" for metric, target in table.columns]
    temp = output.with_suffix(".partial")
    metrics.to_parquet(temp, index=False)
    temp.replace(output)
    temp = summary.with_suffix(".partial")
    table.to_csv(temp)
    temp.replace(summary)
    print(f"{len(metrics)} metrics saved to {output} and {summary}")


if __name__ == "__main__":
    main()
