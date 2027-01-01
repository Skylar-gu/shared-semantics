"""Recount split edits, the resulting score interactions and matched shams."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.audit_negation import digest, read, records


def analyze(folder, parent, lang, rows):
    data = records(folder, lang, 14)
    lookup = {(r["arm"], r["render_id"]): r for r in data}
    assert len(lookup) == len(data) == 2688
    prior = {(r["arm"], r["render_id"]): r for r in records(parent, lang, 14)}
    edits = torch.load(
        folder / f"{lang}-vectors.pt", map_location="cpu", weights_only=True
    )
    s = edits["seeing"].double().flatten()
    n = (
        torch.load(
            parent / f"{lang}-vectors.pt", map_location="cpu", weights_only=True
        )["negation"]
        .double()
        .flatten()
    )
    torch.testing.assert_close(
        edits["parallel"].double().flatten(),
        n * (n @ s) / (n @ n),
        atol=1e-5,
        rtol=1e-5,
    )
    for k, h in [("minus_mean", "parallel"), ("angle_control", "complement")]:
        a, b = edits[k].double().flatten(), edits[h].double().flatten()
        assert abs(float(a @ b) / (a.norm() * b.norm())) < 1e-5
        torch.testing.assert_close(a + b, s, atol=1e-5, rtol=1e-5)
    labels = {(r["world_id"], r["visible"], r["query"]): r["gold"] for r in rows}
    pairs = []
    for arm, vec in edits.items():
        drift = 0
        for r in rows:
            key = r["render_id"]
            z = lookup[arm, key]
            clean = lookup["clean", key]
            if (arm, key) in prior:
                drift += int(prior[arm, key]["logits"] != z["logits"])
            assert abs(float(vec.norm()) - z["norm"]) < 0.05 * max(
                1.0, float(vec.norm())
            )
            x = np.array(z["logits"])
            c = np.array(clean["logits"])
            a = r["codes"].index(r["gold"])
            b = r["codes"].index(labels[r["world_id"], not r["visible"], r["query"]])
            assert (a != b) == (r["query"] == "observer")
            assert z["pred"] == r["codes"][x.argmax()]
            assert z["margin"] == x[a] - np.delete(x, a).max()
            pairs.append(
                {
                    "world": r["world_id"],
                    "cluster": r["cluster"],
                    "seen": r["visible"],
                    "query": r["query"],
                    "arm": arm,
                    "eligible": c[a] > np.delete(c, a).max(),
                    "win": x[b] > np.delete(x, b).max(),
                    "gain": (x[b] - x[a]) - (c[b] - c[a]),
                    "stable": x.argmax() == c.argmax(),
                    "tie": (x == x.max()).sum() > 1,
                }
            )
        print(
            lang,
            arm,
            "length",
            round(float(vec.norm()), 3),
            "logit rows differing",
            drift if arm not in ("parallel", "complement") else "new",
        )
    df = pd.DataFrame(pairs)
    summary = []
    interaction = []
    for seen, sub in df.groupby("seen"):
        direction = "remove" if seen else "add"
        header = {"language": lang, "direction": direction}
        controls = sub[sub["query"] != "observer"].pivot(
            index=["world", "arm"], columns="query", values="stable"
        )
        obs = sub[sub["query"] == "observer"].set_index(["world", "arm"])
        assert len(obs) == 56 * 6 and controls.shape == (56 * 6, 3)
        obs["keep"] = controls.all(axis=1)
        for arm, h in obs.groupby(level="arm"):
            g = h[h.eligible]
            summary.append(
                {
                    **header,
                    "arm": arm,
                    "n": len(g),
                    "wins": g.win.sum(),
                    "joint": (g.win & g.keep).sum(),
                    "ties": g.tie.sum(),
                    "gain": g.gain.mean(),
                    "shifted": (g.gain > 0).sum(),
                    "unconditional": h.win.sum(),
                    "all": len(h),
                }
            )
        good = obs[obs.eligible].reset_index()
        gain = good.pivot(index=["cluster", "world"], columns="arm", values="gain")
        win = good.pivot(index=["cluster", "world"], columns="arm", values="win")
        assert gain.notna().all().all() and not win.clean.any()
        draws = np.random.default_rng(30).integers(28, size=(5000, 28))

        def estimate(x, samples=draws):
            groups = (
                x.groupby(level=0)
                .agg(["sum", "count"])
                .reindex(range(28), fill_value=0)
            )
            a, b = groups.to_numpy()[samples].sum(1).T
            return np.quantile(a / b, [0.025, 0.975])

        differences = []
        for a, b in [("parallel", "minus_mean"), ("complement", "angle_control")]:
            delta = gain.seeing - gain[a] - gain[b]
            lo, hi = estimate(delta)
            differences.append(delta)
            interaction.append(
                {
                    **header,
                    "split": a,
                    "n": len(win),
                    "full": win.seeing.sum(),
                    "neither": (win.seeing & ~win[a] & ~win[b]).sum(),
                    "only_a": (win.seeing & win[a] & ~win[b]).sum(),
                    "only_b": (win.seeing & win[b] & ~win[a]).sum(),
                    "both": (win.seeing & win[a] & win[b]).sum(),
                    "interaction": delta.mean(),
                    "lo": lo,
                    "hi": hi,
                }
            )
        diff = differences[0] - differences[1]
        lo, hi = estimate(diff)
        interaction.append(
            {
                **header,
                "split": "actual_minus_control",
                "n": len(diff),
                "interaction": diff.mean(),
                "lo": lo,
                "hi": hi,
            }
        )
    return summary, interaction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path, default=Path("runs/negation-v1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    m = read(args.folder / "manifest.json")
    status = read(args.folder / "status.json")
    dev = read(args.parent / "panels.json")["dev"]
    assert m["dev"] == digest(dev) and m["parent"] == digest(
        read(args.parent / "manifest.json")
    )
    assert (
        status["complete"]
        and digest(m) == status["manifest"]
        and status["rows"] == 8064
    )
    results = [analyze(args.folder, args.parent, l, dev[l]) for l in dev]
    args.out.mkdir(exist_ok=True, parents=True)
    for index, name in enumerate(("parts", "interaction")):
        x = pd.DataFrame([r for result in results for r in result[index]])
        x.to_csv(args.out / f"{name}.csv", index=False)
        print(x.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
