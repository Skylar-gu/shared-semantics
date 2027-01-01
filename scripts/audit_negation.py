"""Independent recount of the multi-verb study, using the saved logits only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def records(folder, lang, n):
    files = sorted(folder.glob(f"{lang}-??.json"))
    assert [p.name for p in files] == [f"{lang}-{i:02}.json" for i in range(n)]
    return [r for f in files for r in read(f)]


def recount(folder, parent, lang, rows, original):
    ids = [r["render_id"] for r in rows]
    assert len(set(ids)) == len(rows) == 448
    id_set = set(ids)
    assert [r for r in original if r["render_id"] in id_set] == rows
    labels = {(r["world_id"], r["visible"], r["query"]): r["gold"] for r in rows}
    assert len(labels) == 448
    observer = []
    y = []
    alt = []
    for r in rows:
        k = (r["world_id"], not r["visible"], r["query"])
        y.append(r["codes"].index(r["gold"]))
        alt.append(r["codes"].index(labels[k]))
        observer.append(r["query"] == "observer")
        assert hashlib.sha256(r["text"].encode()).hexdigest() == r["prompt_checksum"]
    y, alt, obs = map(np.asarray, (y, alt, observer))
    assert np.array_equal(y != alt, obs) and obs.sum() == 112
    assert [r["query"] for r in rows] == [
        "observer",
        "unrelated",
        "physical",
        "mover",
    ] * 112
    for i in range(0, len(rows), 4):
        assert (
            len(
                {
                    (
                        r["world_id"],
                        r["visible"],
                        r["cluster"],
                        tuple(r["ids"][: r["positions"]["event_end"] + 1]),
                    )
                    for r in rows[i : i + 4]
                }
            )
            == 1
        )
    cluster = np.array([r["cluster"] for r in rows])[obs]
    assert np.array_equal(cluster, np.repeat(np.arange(28), 4))
    seen = np.array([r["visible"] for r in rows])[obs]
    assert np.array_equal(seen, np.tile([False, True], 56))
    assert all(
        rows[i]["world_id"] == rows[i + 4]["world_id"] for i in range(0, len(rows), 8)
    )
    src = records(folder, lang, 14)
    lookup = {(r["arm"], r["render_id"]): r for r in src}
    vectors = torch.load(
        folder / f"{lang}-vectors.pt", map_location="cpu", weights_only=True
    )
    assert len(lookup) == len(src) == len(vectors) * len(rows) == 6272
    old = {(r["arm"], r["render_id"]): r for r in records(parent, lang, 28)}

    def logits(arm):
        return np.array([lookup[arm, k]["logits"] for k in ids])

    def margins(x, label):
        values = np.where(label[:, None] == np.arange(3)[None, :], -np.inf, x)
        return x[np.arange(len(label)), label] - values.max(1)

    clean = logits("clean")
    valid = margins(clean, y)[obs] > 0
    eligible = valid.sum()
    draws = np.random.default_rng(30).integers(28, size=(5000, 28))

    def sums(arr):
        return np.bincount(cluster, weights=arr, minlength=28)[draws].sum(1)

    den = sums(valid)
    wins = {}
    joint = {}
    out = []
    for arm, vec in vectors.items():
        z = logits(arm)
        assert np.isfinite(z).all()
        m = margins(z, y)
        for r, k, s, t in zip(rows, ids, z, m, strict=True):
            record = lookup[arm, k]
            assert record["margin"] == t and r["codes"][s.argmax()] == record["pred"]
        norm = np.array([lookup[arm, k]["norm"] for k in ids])
        goal = float(vec.norm())
        if goal:
            assert np.max(abs(norm / goal - 1)) < 0.05
        else:
            assert arm == "clean" and not norm.any()
        spread = np.ptp(norm.reshape(-1, 4), axis=1).max() / max(1.0, goal)
        assert spread < 0.001
        stable = (z.argmax(1) == clean.argmax(1)).reshape(112, 4)
        control_ok = (m > 0).reshape(112, 4)[:, 1:]
        hit = margins(z, alt)[obs] > 0
        win = hit & valid
        preserved = win & stable[:, 1:].all(1)
        wins[arm] = win
        joint[arm] = preserved
        lo, hi = np.quantile(sums(win) / den, [0.025, 0.975])
        jlo, jhi = np.quantile(sums(preserved) / den, [0.025, 0.975])
        tie = (z[obs] == z[obs].max(1, keepdims=True)).sum(1) > 1
        g = np.arange(448)
        shift = ((z[g, alt] - z[g, y]) - (clean[g, alt] - clean[g, y]))[obs]
        row = {
            "language": lang,
            "arm": arm,
            "changed_pairs": 56,
            "both_clean": valid.reshape(56, 2).all(1).sum(),
            "trials": 112,
            "eligible": eligible,
            "strict": win.sum(),
            "lo": lo,
            "hi": hi,
            "ties": (valid & tie).sum(),
            "all_counterfactual": hit.sum(),
            "joint": preserved.sum(),
            "joint_lo": jlo,
            "joint_hi": jhi,
            "add": win[~seen].sum(),
            "add_n": valid[~seen].sum(),
            "remove": win[seen].sum(),
            "remove_n": valid[seen].sum(),
            "stable_unrelated": stable[:, 1].sum(),
            "stable_physical": stable[:, 2].sum(),
            "stable_mover": stable[:, 3].sum(),
            "all_controls_correct": control_ok.all(1).sum(),
            "mean_margin_gain": shift.mean(),
            "declared_length": goal,
            "applied_length": norm.mean(),
            "max_question_spread": spread,
        }
        if arm in ("clean", "seeing"):
            prev = np.array([old[arm, k]["logits"] for k in ids])
            row["previous_choices_changed"] = (prev.argmax(1) != z.argmax(1)).sum()
            row["previous_observers_changed"] = (prev.argmax(1) != z.argmax(1))[
                obs
            ].sum()
        out.append(row)
    paired = []
    for first, second in [
        ("seeing", "minus_liking"),
        ("seeing", "minus_mean"),
        ("seeing", "minus_mean_scaled"),
        ("shorter_seeing", "minus_mean"),
        ("angle_control", "minus_mean"),
        ("negation_scaled", "random_difference"),
        ("negation", "random_difference"),
        ("seeing", "per_token"),
        ("seeing", "minus_span"),
        ("seeing", "minus_span_scaled"),
        ("span_angle_control", "minus_span"),
        ("minus_mean", "minus_span"),
        ("minus_mean_scaled", "random_difference"),
    ]:
        for metric, table in (("strict", wins), ("joint", joint)):
            d = table[first].astype(int) - table[second]
            lo, hi = np.quantile(sums(d) / den, [0.025, 0.975])
            paired.append(
                {
                    "language": lang,
                    "metric": metric,
                    "first": first,
                    "second": second,
                    "eligible": eligible,
                    "first_only": (d == 1).sum(),
                    "second_only": (d == -1).sum(),
                    "difference": d.sum() / eligible,
                    "lo": lo,
                    "hi": hi,
                }
            )
    return out, paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=Path("runs/preference-edit-v2"))
    args = parser.parse_args()
    manifest = read(args.folder / "manifest.json")
    status = read(args.folder / "status.json")
    assert (
        status["complete"]
        and status["manifest"] == digest(manifest)
        and status["rows"] == 18816
    )
    panels = read(args.folder / "panels.json")
    old = read(args.parent / "panels.json")
    assert digest(old["dev"]) == read(args.parent / "manifest.json")["dev"]
    summary, changes = [], []
    for k in ("dev", "train"):
        assert digest(panels[k]) == manifest[k]
    for lang, rows in panels["dev"].items():
        assert not {r["world"] for r in panels["train"][lang]} & {
            r["world_id"] for r in rows
        }
        out, paired = recount(args.folder, args.parent, lang, rows, old["dev"][lang])
        summary.extend(out)
        changes.extend(paired)
    args.out.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(summary)
    df.to_csv(args.out / "causal.csv", index=False)
    pd.DataFrame(changes).to_csv(args.out / "paired.csv", index=False)
    print(
        df[
            ["language", "arm", "eligible", "strict", "joint", "add", "remove", "ties"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
