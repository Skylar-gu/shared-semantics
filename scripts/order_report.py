"""Linked option-order comparisons. All labels denote physical boxes."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ("en", "fr", "zh")
ARCHIVE = Path("reports/evidence/jan01/box-controls/cases.csv")


def archive():
    df = pd.read_csv(ARCHIVE)
    out = {}
    for lang in LANGS:
        d = df[(df.language == lang) & df.form.isin(["base", "order"])].sort_values(
            ["parent", "form", "shared", "visible"]
        )
        assert (
            len(d) == 384
            and not d.duplicated(["parent", "form", "shared", "visible"]).any()
        )
        assert list(d.parent.unique()) == list(range(48, 96))

        def get(k, frame=d):
            return frame[k].to_numpy().reshape(48, 2, 4)

        for q, s in (("stationary", ""), ("intended", "_target")):
            out[q, lang] = (
                get("clean" + s),
                get("fixed" + s),
                get("clean" + s + "_tie") | get("fixed" + s + "_tie"),
            )
    return out


def counts(a, b, i, j, subset):
    """Sufficient counts per original layout, preserving all correlated observations."""
    x, y, t = (v[:, i, :] for v in a)
    u, v, r = (v[:, j, :] for v in b)
    keep = {"all": np.ones_like(t), "untied": ~(t | r), "matched_start": x == u}[subset]
    both = (x != y) & (u != v)
    same = both & (x == u) & (y == v)
    rows = [keep, keep & ((x != y) | (u != v)), keep & both, keep & same]
    return np.stack([z.sum(axis=(1, 2)) for z in rows], axis=1)


def ratio(n, d):
    return np.divide(n, d, out=np.full_like(n, np.nan, dtype=float), where=d > 0)


def comparisons(data, arm):
    n, k, _ = data["stationary", "en"][0].shape
    draws = np.random.default_rng(147).multinomial(n, [1 / n] * n, 5000)
    i, j = np.triu_indices(k, 1)
    diag = np.arange(k)
    output = []
    for q in ["stationary", "intended"]:
        for l, h in combinations(LANGS, 2):
            a, b = data[q, l], data[q, h]
            for subset in ["all", "untied", "matched_start"]:
                contexts = {
                    "within": counts(a, a, i, j, subset) + counts(b, b, i, j, subset),
                    "matched": counts(a, b, diag, diag, subset),
                    "different": counts(a, b, i, j, subset)
                    + counts(a, b, j, i, subset),
                }
                for name, mat in contexts.items():
                    total, union, both, exact = mat.sum(axis=0)
                    r = ratio(exact, union)
                    samples = draws @ mat
                    boots = ratio(samples[:, 3], samples[:, 1])
                    if name == "within":
                        ref, baseline = r, boots
                    valid = np.isfinite(boots - baseline)
                    ci = (
                        np.quantile(
                            (boots - baseline)[valid],
                            [0.025, 0.975, 1 / 120, 119 / 120],
                        )
                        if valid.any()
                        else [np.nan] * 4
                    )
                    output.append(
                        {
                            "arm": arm,
                            "query": q,
                            "pair": l + "-" + h,
                            "subset": subset,
                            "comparison": name,
                            "n": total,
                            "union": union,
                            "both": both,
                            "exact": exact,
                            "rate": r,
                            "difference": r - ref,
                            "lo": ci[0],
                            "hi": ci[1],
                            "lo_family": ci[2],
                            "hi_family": ci[3],
                            "valid": valid.sum(),
                        }
                    )
    return pd.DataFrame(output)


def panel(folder):
    """Arrays are layout × order × direction × question × original code."""

    def read(name):
        return json.loads((folder / f"{name}.json").read_text())

    import hashlib

    status = read("status")
    if not status["complete"] or any(
        hashlib.sha256((folder / name).read_bytes()).hexdigest() != h
        for name, h in status["hashes"].items()
    ):
        raise ValueError("Invalid run")
    worlds, _, prompts = read("panels")["recipient"]
    orders = np.array(read("manifest")["orders"])

    def arm(name):
        arrays = []
        for i in range(6):
            rows = read(f"{i}-{name}")
            assert [r["id"] for r in rows] == [p["render_id"] for p in prompts]
            arrays.append(np.array([r["logits"] for r in rows]).reshape(96, 2, 4, 3))
        return np.stack(arrays, axis=1)

    mapping = np.array(
        [[p["code_to_index"][c] for c in p["codes"]] for p in prompts]
    ).reshape(96, 1, 2, 4, 3)
    gold = np.array([p["codes"].index(p["gold"]) for p in prompts]).reshape(96, 1, 2, 4)
    occupied = []
    for w in worlds:
        e = w["variants"]["0"]["events"][0]
        occupied.append(e["destination"] == w["initial"][1 - e["object"]])
    return dict(
        mapping=mapping,
        gold=gold,
        shared=np.array(occupied),
        orders=orders,
        worlds=worlds,
        **{a: arm(a) for a in ("clean", "common", "local")},
    )


def margin(x, gold):
    return np.take_along_axis(x, gold[..., None], -1)[..., 0] - np.where(
        np.arange(3) == gold[..., None], -np.inf, x
    ).max(-1)


def metrics(p, arm, average=False):
    a, b = p["clean"], p[arm]
    if average:
        a, b = a.mean(axis=1, keepdims=True), b.mean(axis=1, keepdims=True)
    physical = []
    for s in (a, b):
        physical.append(
            np.take_along_axis(p["mapping"], s.argmax(-1)[..., None], -1)[..., 0]
        )
    x, y = physical
    tied = ((a == a.max(-1, keepdims=True)).sum(-1) > 1) | (
        (b == b.max(-1, keepdims=True)).sum(-1) > 1
    )
    g = p["gold"]
    before = margin(a, g)
    after = margin(b, g)
    target = margin(b, g[:, :, ::-1])[:, :, :, 0] > 0
    return {
        "clean": x,
        "edited": y,
        "tied": tied,
        "delta": after[:, :, :, 1] - before[:, :, :, 1],
        "observer": before[:, :, :, 0] > 0,
        "correct": before[:, :, :, 1] > 0,
        "edited_correct": after[:, :, :, 1] > 0,
        "changed": x[:, :, :, 1] != y[:, :, :, 1],
        "counter": target,
        "joint": target
        & (before[:, :, :, 0] > 0)
        & (x[:, :, :, 1:] == y[:, :, :, 1:]).all(-1),
    }


def contrast(x, y, draws):
    # Both sides weight each layout equally, even for the 6-to-1 voting comparison.
    a, b = (z.reshape(len(z), -1).mean(1) for z in (x, y))
    lo, hi = np.quantile(draws @ (a - b) / len(x), [0.025, 0.975])
    return {
        "a": a.mean(),
        "b": b.mean(),
        "difference": (a - b).mean(),
        "lo": lo,
        "hi": hi,
    }


def followups(p, arm, lang, m):
    combined = metrics(p, arm, True)
    draws = np.random.default_rng(147).multinomial(96, [1 / 96] * 96, 5000)
    # Position of the gold option in each rendered list
    position = (p["orders"][None, :, None, :] == p["gold"][:, :, :, 1, None]).argmax(-1)
    assert np.all((position == 0).sum(axis=1) == 2)
    for k in ("observer", "correct", "edited_correct", "changed", "counter", "joint"):
        z = m[k]
        yield dict(
            arm=arm,
            language=lang,
            metric=k,
            test="mean_logits_minus_individual",
            **contrast(combined[k], z, draws),
        )
        if k in ("correct", "edited_correct", "changed"):
            first, last = (z[position == j].reshape(96, -1) for j in (0, 2))
            yield dict(
                arm=arm,
                language=lang,
                metric=k,
                test="first_minus_last",
                **contrast(first, last, draws),
            )


def center(x, shared):
    z = x.copy()
    for flag in (False, True):
        mask = shared == flag
        z[mask] -= x[mask].mean(axis=0)
    return z


def correlations(deltas, shared, arm):
    for adjustment in ("raw", "centered"):
        d = {
            k: (center(v, shared) if adjustment == "centered" else v)
            for k, v in deltas.items()
        }
        for l, h in combinations(LANGS, 2):

            def corr(u, v, values=d):
                return np.corrcoef(
                    values[u].transpose(1, 0, 2).reshape(6, -1),
                    values[v].transpose(1, 0, 2).reshape(6, -1),
                )[:6, 6:]

            cross = corr(l, h)
            off = ~np.eye(6, dtype=bool)
            yield {
                "arm": arm,
                "pair": l + "-" + h,
                "adjustment": adjustment,
                "within": (corr(l, l)[off].mean() + corr(h, h)[off].mean()) / 2,
                "matched": np.diag(cross).mean(),
                "different": cross[off].mean(),
            }


def report(run, out):
    panels = {l: panel(run / l) for l in LANGS}
    ref = panels["en"]
    for p in panels.values():
        for key in ("worlds", "gold", "mapping", "orders", "shared"):
            np.testing.assert_equal(p[key], ref[key])
    comp, follow, margin_rows, trial = [], [], [], []
    for arm in ("common", "local"):
        data = {}
        deltas = {}
        for lang, p in panels.items():
            m = metrics(p, arm)
            follow.extend(followups(p, arm, lang, m))
            for q, name in enumerate(("intended", "stationary")):
                data[name, lang] = tuple(
                    m[k][:, :, :, q] for k in ("clean", "edited", "tied")
                )
            deltas[lang] = m["delta"]
            i, o, v = np.indices(m["delta"].shape)
            rows = {
                "arm": arm,
                "language": lang,
                "layout": i.ravel(),
                "order": o.ravel(),
                "visible": v.ravel(),
                "shared": p["shared"][i.ravel()],
            }
            for key, arr in m.items():
                if arr.ndim == 4:
                    rows[key] = arr[:, :, :, 1].ravel()
                    rows[key + "_target"] = arr[:, :, :, 0].ravel()
                else:
                    rows[key] = arr.ravel()
            trial.append(pd.DataFrame(rows))
        comp.append(comparisons(data, arm))
        margin_rows.extend(correlations(deltas, ref["shared"], arm))
    trials = pd.concat(trial)
    trials.to_csv(out / "cases.csv", index=False)
    group = ["arm", "language", "shared"]
    repeat = trials.groupby(group + ["layout", "visible"]).changed.sum().reset_index()
    repeat.groupby(group).changed.value_counts().unstack(fill_value=0).reindex(
        columns=range(7), fill_value=0
    ).to_csv(out / "repetition.csv")
    trials.groupby(["arm", "language", "order"]).agg(
        {
            k: "sum"
            for k in (
                "observer",
                "correct",
                "edited_correct",
                "changed",
                "counter",
                "joint",
                "tied",
                "tied_target",
            )
        }
    ).to_csv(out / "orders.csv")
    pd.concat(comp).to_csv(out / "agreement.csv", index=False)
    pd.DataFrame(margin_rows).to_csv(out / "margins.csv", index=False)
    pd.DataFrame(follow).to_csv(out / "followups.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    comparisons(archive(), "archive").to_csv(args.out / "archive.csv", index=False)
    if args.run:
        report(args.run, args.out)
