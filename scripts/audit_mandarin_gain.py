"""Recompute qualification gains and strict four-question Mandarin outcomes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PARENT = Path("runs/qwen-holdout-a100-v1")


def load(p):
    return json.loads(p.read_text())


def audit(run):
    meta = load(run / "manifest.json")
    status = load(run / "status.json")
    assert (
        status["complete"]
        and meta["axes"]
        == hashlib.sha256((PARENT / "zh-axes.pt").read_bytes()).hexdigest()
    )
    arrays = torch.load(PARENT / "zh-axes.pt", weights_only=True, map_location="cpu")[
        "projected"
    ]
    x = arrays["recipient-zh"].double().numpy()[:48]

    def distance(lang):
        y = arrays["donor-" + lang].double().numpy()[:48, ::-1]
        return np.linalg.norm(y - x, axis=-1).mean(0)

    gains = distance("en") / distance("zh")
    np.testing.assert_allclose(meta["gains"], gains, rtol=1e-5)
    print("Gains", gains)
    worlds, _, prompts = load(run / "panel.json")
    original, _, old = load(PARENT / "recipient-zh-panel.json")
    texts = {r["text"] for r in old}
    valid = np.ones(48, bool)
    for lang in ("en", "fr", "zh"):
        for r in load(PARENT / f"donor-{lang}-clean.json"):
            j = int(r["world_id"][-3:]) - 48
            if j >= 0:
                valid[j] &= r["margin"] > 0
    assert len(worlds) == 96 and len(prompts) == 768
    anchored = []
    for i, w in enumerate(worlds):
        j = 48 + i % 48
        p = original[j]
        assert w["parent"] == p["world_id"]
        e = p["variants"]["0"]["events"][0]
        o = e["object"]
        origin, other = p["initial"][o], p["initial"][1 - o]
        dest = other if i >= 48 else 3 - origin - other
        anchored.append(dest == e["destination"])
        for k, r in enumerate(prompts[i * 8 : i * 8 + 8]):
            q = k % 4
            assert r["query"] == ("observer", "unrelated", "physical", "mover")[q]
            assert r["visible"] == (k >= 4) and r["world_id"] == w["world_id"]
            assert r["code_to_index"][r["gold"]] == (
                origin if q == 0 and k < 4 else other if q == 1 else dest
            )
            assert (r["text"] in texts) == anchored[-1]
    anchored = np.asarray(anchored)
    assert anchored.sum() == 48
    codes = np.array([p["codes"] for p in prompts])
    gold = np.array([p["gold"] for p in prompts]).reshape(96, 2, 4)
    output = []
    details = []
    for arm in ("clean", "en", "zh", "uniform", "directional"):
        path = run / (arm + ".json")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == status["hashes"][arm]
        rows = load(path)
        assert [r["render_id"] for r in rows] == [p["render_id"] for p in prompts]
        logits = np.array([r["logits"] for r in rows])
        assert logits.shape == (768, 3) and np.isfinite(logits).all()
        choice = codes[np.arange(768), logits.argmax(1)].reshape(96, 2, 4)
        top = (logits == logits.max(1, keepdims=True)).sum(1).reshape(96, 2, 4) == 1
        np.testing.assert_array_equal(choice.ravel(), [r["pred"] for r in rows])
        if arm == "clean":
            clean = choice
            mask = (
                (clean[:, :, 0] == gold[:, :, 0])
                & top[:, :, 0]
                & np.tile(valid, 2)[:, None]
            )
            print(
                "Strict observer pairs",
                ((clean[:, :, 0] == gold[:, :, 0]) & top[:, :, 0]).all(1).sum(),
            )
            continue
        assert [r["prompt_checksum"] for r in rows] == [
            p["prompt_checksum"] for p in prompts
        ]
        shifts = np.array([r["shift"] for r in rows]).reshape(96, 2, 4, 4)
        np.testing.assert_array_equal(shifts, shifts[:, :, :1].repeat(4, axis=2))
        if arm == "zh":
            local = shifts
        if arm in ("uniform", "directional"):
            multiplier = gains[0] if arm == "uniform" else gains[None, :, None, None]
            np.testing.assert_allclose(shifts, local * multiplier, rtol=2e-5, atol=2e-4)
        stable = choice[:, :, 1:] == clean[:, :, 1:]
        hit = (choice[:, :, 0] == gold[:, ::-1, 0]) & top[:, :, 0]
        for v in (0, 1):
            for i in range(96):
                details.append(
                    {
                        "arm": arm,
                        "parent": i % 48 + 48,
                        "seen": bool(v),
                        "shared": i >= 48,
                        "eligible": mask[i, v],
                        "win": hit[i, v],
                        "stable": stable[i, v].all(),
                    }
                )
            for scope, take in [
                ("all", np.ones(96, bool)),
                ("original", anchored),
                ("alternate", ~anchored),
            ]:
                accepted = take & mask[:, v]
                wins = accepted & hit[:, v]
                output.append(
                    {
                        "arm": arm,
                        "seen": bool(v),
                        "scope": scope,
                        "n": take.sum(),
                        "eligible": accepted.sum(),
                        "wins": wins.sum(),
                        "all_wins": hit[take, v].sum(),
                        "joint": (wins & stable[:, v].all(1)).sum(),
                        "ties": (~top[take, v, 0]).sum(),
                        **{
                            k: stable[take, v, j].sum()
                            for j, k in enumerate(("stationary", "physical", "mover"))
                        },
                    }
                )
    return pd.DataFrame(output), pd.DataFrame(details)


def differences(cases):
    draws = np.random.default_rng(93).multinomial(48, [1 / 48] * 48, 5000)
    keys = ["parent", "shared", "seen"]

    def aligned(arm):
        return cases[cases.arm == arm].set_index(keys).sort_index()

    ref = aligned("zh")
    if len(ref) != 192 or not ref.index.is_unique:
        raise ValueError("Wrong linked panel")
    mask = ref.eligible.to_numpy()
    den = draws @ mask.reshape(48, 4).sum(1)
    output = []
    for arm in ("en", "uniform", "directional"):
        g = aligned(arm)
        if not ref.eligible.equals(g.eligible):
            raise ValueError("Mask changed")
        for metric in ("win", "joint"):

            def outcomes(x, key=metric):
                return x.win & x.stable if key == "joint" else x.win

            delta = (
                outcomes(g).astype(int) - outcomes(ref).astype(int)
            ).to_numpy() * mask
            num = draws @ delta.reshape(48, 4).sum(1)
            lo, hi = np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975])
            output.append(
                {
                    "arm": arm,
                    "metric": metric,
                    "eligible": mask.sum(),
                    "extra": delta.sum(),
                    "difference": delta.sum() / mask.sum(),
                    "low": lo,
                    "high": hi,
                }
            )
    return pd.DataFrame(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary, cases = audit(args.run)
    args.out.mkdir(exist_ok=False, parents=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    cases.to_csv(args.out / "cases.csv", index=False)
    differences(cases).to_csv(args.out / "differences.csv", index=False)
    print(summary.loc[summary.scope.eq("all")].to_string(index=False))
