"""Independent word cosine check and descriptive random difference baseline."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def cosine(a, b):
    return np.sum(unit(a) * unit(b), axis=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pairs = json.loads((args.folder / "manifest.json").read_text())["random"]
    assert sorted(i for pair in pairs for i in pair) == list(range(6, 30))
    df = pd.read_csv(args.out / "words.csv")
    results = []
    for lang in ("en", "fr", "zh"):
        data = json.loads((args.folder / f"{lang}.json").read_text())
        y = (
            torch.load(
                args.folder / f"{lang}.pt", weights_only=True, map_location="cpu"
            )
            .numpy()
            .astype("float64")
            .reshape(57, 30, 3, -1)
        )
        for i in range(57):
            batch = data[30 * i : 30 * i + 30]
            assert len({tuple(r["ids"][: -r["n"]]) for r in batch}) == 1
            assert len({r["world"] for r in batch}) == 1
        for group, x in [("isolated", y[:1]), ("story", y[1:])]:
            bank = {r["word"]: x[:, i] for i, r in enumerate(data[:30])}
            for r in df.query("language==@lang and context==@group").itertuples():
                if r.kind in ("delta", "unit_delta"):
                    z = x if r.kind == "delta" else unit(x)
                    a, b = z[:, 0] - z[:, 4], z[:, 1] - z[:, 5]
                else:
                    a, b = [bank[k] for k in r.pair.split(" / ")]
                np.testing.assert_allclose(
                    cosine(a, b).mean(0), [r.cosine, r.unit_tokens, r.last], atol=1e-8
                )
            for form, z in [("raw", x[:, :, 0]), ("unit", unit(x[:, :, 0]))]:
                delta = np.array([z[:, i] - z[:, j] for i, j in pairs])
                baseline = np.array(
                    [
                        cosine(delta[i], delta[j]).mean()
                        for i, j in combinations(range(12), 2)
                    ]
                )
                results.append(
                    {
                        "language": lang,
                        "context": group,
                        "form": form,
                        "see_like": cosine(z[:, 0] - z[:, 4], z[:, 1] - z[:, 5]).mean(),
                        "random_mean": baseline.mean(),
                        "random_abs": abs(baseline).mean(),
                        "random_min": baseline.min(),
                        "random_max": baseline.max(),
                    }
                )
    result = pd.DataFrame(results)
    result.to_csv(args.out / "word-deltas.csv", index=False)
    print(result.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
