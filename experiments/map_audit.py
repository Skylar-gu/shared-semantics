"""Recount development scores and audit the fitted geometry. CPU, no inference."""

import argparse
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from shared_computation.splits import build_split

LANGS = ("en", "fr", "zh")
ARMS = ("mapped", "random_map", "shuffled")
ROOT = Path("runs/transport-dev")
OUTPUT = Path("reports/evidence/iteration/map-audit.json")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate_ids(ids):
    panel = [
        w["world_id"]
        for w in build_split(30, "fit")
        if len(w["variants"]["0"]["events"]) == 1
    ][64:128]
    check(
        len(panel) == 64 and ids == [w for w in panel for _ in range(2)],
        "Expected the exact disjoint map-fit IDs and row order",
    )


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def center(x):
    return x - x.mean(0)


def contrast(x):
    return x[1::2] - x[::2]


def polar(cross):
    left, _, right = np.linalg.svd(cross, full_matrices=False)
    return left @ right


def fit(x, y):
    return polar(center(x).T @ center(y))


def spectrum(x):
    values = np.linalg.svd(x, compute_uv=False) ** 2
    return (values / values.sum()).tolist()


def dominance(x):
    d = contrast(x)
    return {
        "centered_rows_spectrum": spectrum(center(x)),
        "contrasts_spectrum": spectrum(d),
        "demeaned_contrasts_spectrum": spectrum(center(d)),
        "mean_contrast_energy": float(len(d) * np.sum(d.mean(0) ** 2) / np.sum(d**2)),
        "mean_contrast_norm": float(np.linalg.norm(d.mean(0))),
    }


def held_out(x, y):
    """Refit in each fold. Neighboring reciprocal pairs stay together."""
    dx, dy = contrast(x), contrast(y)
    n = len(dx)
    check(n % 16 == 0, "Expected eight folds of whole reciprocal pairs")
    align = []
    full = []
    signed = []
    residual = []
    base = []
    for test in np.split(np.arange(n), 8):
        mask = np.ones(n, dtype=bool)
        mask[test] = False
        q = fit(x[mask.repeat(2)], y[mask.repeat(2)])
        xm, ym = dx[mask].mean(0), dy[mask].mean(0)
        pred = dx[test] @ q
        # The signed control knows the flip and training means, no held-out donor vector.
        fixed = np.linalg.norm(dx[mask], axis=1).mean() * unit(ym)
        full.extend(pred - dy[test])
        signed.extend(fixed - dy[test])
        align.extend(unit(pred) @ unit(ym))
        # Diagnostic only. Do world deviations generalize beyond the training mean?
        base.extend(dy[test] - ym)
        residual.extend((dx[test] - xm) @ q - (dy[test] - ym))
    return {
        "n": n,
        "folds": 8,
        "mean_cosine_to_training_target_mean": float(np.mean(align)),
        "min_cosine_to_training_target_mean": float(np.min(align)),
        "map_rmse": float(np.sqrt(np.mean(np.square(full)))),
        "signed_mean_rmse": float(np.sqrt(np.mean(np.square(signed)))),
        "target_mean_rmse": float(np.sqrt(np.mean(np.square(base)))),
        "translated_map_residual_r2": float(
            1 - np.sum(np.square(residual)) / np.sum(np.square(base))
        ),
    }


def nulls(x, y, rng, draws):
    """Estimate geometric nulls only, without generating outcomes."""
    vx, vy = unit(contrast(x).mean(0)), unit(contrast(y).mean(0))
    n, k = x.shape
    xc, yc = center(x), center(y)
    cosines = {key: [] for key in ("rows", "worlds", "haar")}
    balances = []
    for start in range(0, draws, 256):
        count = min(draws - start, 256)

        def shuffle(m, count=count):
            return rng.permuted(np.broadcast_to(np.arange(m), (count, m)), axis=1)

        rows = shuffle(n)
        balances.extend((rows % 2 == np.arange(n) % 2).sum(1) - n // 2)
        worlds = (shuffle(n // 2)[:, :, None] * 2 + np.arange(2)).reshape(count, n)
        for key, perm in [("rows", rows), ("worlds", worlds)]:
            q = polar(xc.T @ yc[perm])
            cosines[key].extend((vx @ q) @ vy)
        q, r = np.linalg.qr(rng.normal(size=(count, k, k)))
        q = q * np.sign(np.diagonal(r, axis1=-2, axis2=-1))[:, None, :]
        cosines["haar"].extend((vx @ q) @ vy)
    out = {}
    for key, values in cosines.items():
        a = np.array(values)
        out[key] = {
            "cosine_quantiles_025_50_975": np.quantile(a, [0.025, 0.5, 0.975]).tolist(),
            "ge_095": int((a >= 0.95).sum()),
            "le_minus095": int((a <= -0.95).sum()),
            "ge_099": int((a >= 0.99).sum()),
            "le_minus099": int((a <= -0.99).sum()),
        }
    b = np.array(balances)
    out["rows"].update(
        non_ties=int((b != 0).sum()),
        sign_agrees=int((b * np.array(cosines["rows"]) > 0).sum()),
    )
    return out


def geometry(data, draws):
    validate_ids(data["ids"])
    coords = {l: data["coordinates"][l].double().numpy() for l in LANGS}
    check(
        all(x.shape == (128, 4) and np.isfinite(x).all() for x in coords.values()),
        "Invalid map coordinates",
    )
    random = torch.Generator(device="cpu").manual_seed(30)
    rng = np.random.default_rng(30)
    result = {}
    for s, t in permutations(LANGS, 2):
        x, y = coords[s], coords[t]
        trial = data["maps"][s, t]
        perm = trial["permutation"].numpy()
        check(
            np.array_equal(perm, torch.randperm(len(x), generator=random).numpy()),
            "Permutation mismatch",
        )
        q, r = torch.linalg.qr(torch.randn(4, 4, generator=random))
        np.testing.assert_allclose(
            trial["random_map"].numpy(), (q * r.diag().sign()).numpy(), atol=2e-6
        )
        pair = {
            "same_visibility_shuffled": int(
                (perm % 2 == np.arange(len(perm)) % 2).sum()
            ),
            "cross_spectrum": spectrum(center(x).T @ center(y)),
            "held_out": held_out(x, y),
            "nulls": nulls(x, y, rng, draws),
        }
        vx, vy = unit(contrast(x).mean(0)), unit(contrast(y).mean(0))
        pair["identity_cosine"] = float(vx @ vy)
        for key in ARMS:
            m = trial[key].double().numpy()
            np.testing.assert_allclose(m @ m.T, np.eye(4), atol=2e-6)
            item = {"cosine": float(unit(vx @ m) @ vy)}
            if key != "random_map":
                target = y if key == "mapped" else y[perm]
                error = "error" if key == "mapped" else "shuffled_error"
                item["rmse"] = float(np.sqrt(np.mean(center(x @ m - target) ** 2)))
                np.testing.assert_allclose(item["rmse"], trial[error], atol=1e-5)
                item["fp64_refit_max_abs"] = float(np.max(np.abs(fit(x, target) - m)))
                check(
                    item["fp64_refit_max_abs"] < 0.005,
                    "Unexpected Procrustes discrepancy",
                )
            pair[key] = item
        result[f"{s}-{t}"] = pair
    return {
        "draws_per_null": draws,
        "seed": 30,
        "languages": {l: dominance(x) for l, x in coords.items()},
        "directions": result,
    }


def read(p):
    return json.loads(p.read_bytes())


def tally(root, cal):
    """Reconstruct gold, donor eligibility and all reported counts from shards."""
    status = read(root / "status.json")
    manifest = read(root / "manifest.json")
    check(
        hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        == status["manifest"],
        "Manifest mismatch",
    )
    check(
        hashlib.sha256((cal / "status.json").read_bytes()).hexdigest()
        == manifest["inputs"]["calibration"],
        "Calibration mismatch",
    )
    dev = [w for w in build_split(31, "dev") if len(w["variants"]["0"]["events"]) == 1]
    matches = {w["world_id"]: dev[i ^ 1]["world_id"] for i, w in enumerate(dev)}
    refs = {}
    for lang in LANGS:
        for r in read(cal / f"{lang}_fresh.json"):
            refs[lang, r["world_id"], r["visible"], r["query"]] = r
    actual = {}
    ledger = {}
    for arm in status["results"]:
        s, t, method = arm.split("-", 2)
        shards = sorted((root / "predictions").glob(arm + "_[0-9]*.json"))
        rows = [r for p in shards for r in read(p)]
        data = {(r["world_id"], r["visible"], r["query"]): r for r in rows}
        check(len(data) == len(rows) == 448, "Incomplete or repeated predictions")
        ledger[arm] = data
        for (w, v, q), r in data.items():
            ref = refs[t, w, v, q]
            check(
                matches[w] == r["donor"] and r["arm"] == arm and r["language"] == t,
                "Donor or arm mismatch",
            )
            check(
                all(
                    r[k] == ref[k]
                    for k in ["gold", "render_id", "codes", "prompt_checksum"]
                ),
                "Different prompt",
            )
            check(
                r["cf_gold"] == refs[t, w, not v, q]["gold"]
                and (r["cf_gold"] != r["gold"]) == (q == "observer"),
                "Counterfactual mismatch",
            )
            for pred, logits in [("pred", "logits"), ("clean", "clean_logits")]:
                check(r[pred] == r["codes"][np.argmax(r[logits])], "Invalid argmax")
    check(len(ledger) == 36 and len(matches) == 56, "Missing arm or development world")

    def good(r):
        return r["clean"] == r["gold"]

    def both(a, w):
        return all(good(a[w, v, "observer"]) for v in (False, True))

    for arm, data in ledger.items():
        s, t, method = arm.split("-", 2)
        src = ledger[f"{s}-{s}-mapped"]
        ref = ledger[f"{t}-{t}-mapped"]
        targets = []
        valid = []
        counts = {"mover": 0, "physical": 0, "unrelated": 0}
        for (w, v, q), r in data.items():
            d = matches[w]
            check(
                r["donor_ok"] == both(src, d) and r["clean"] == ref[w, v, q]["clean"],
                "Eligibility drift",
            )
            if method in ARMS:
                np.testing.assert_allclose(
                    r["patch_norm"],
                    ledger[f"{s}-{t}-mapped"][w, v, q]["patch_norm"],
                    rtol=2e-6,
                )
            if q != "observer":
                counts[q] += int(r["pred"] == r["clean"])
                continue
            donor = refs[s, d, not v, "observer"]
            code = donor["code_ids"][donor["codes"].index(donor["gold"])]
            check(
                not set(donor["codes"]) & set(r["codes"])
                and r["donor_copy"] == (r["top"] == code),
                "Donor code mismatch",
            )
            targets.append(r)
            if good(r) and both(src, d):
                valid.append(r)
        hits = lambda rows: sum(r["pred"] == r["cf_gold"] for r in rows)
        result = {
            "n": len(targets),
            "clean_pairs": sum(both(data, w) for w in matches),
            "clean_observer": sum(map(good, targets)),
            "clean_physical": sum(
                good(r) for r in data.values() if r["query"] == "physical"
            ),
            "preserved": counts,
            "copy": sum(r["donor_copy"] for r in targets),
            "all_hits": hits(targets),
            "hits": hits(valid),
            "eligible": len(valid),
        }
        for v in (False, True):
            subset = [r for r in valid if r["visible"] == v]
            result["seen" if v else "missed"] = [hits(subset), len(subset)]
        check(result == status["results"][arm], f"Independent count differs for {arm}")
        actual[arm] = result
    return actual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    maps = ROOT / "maps.pt"
    result = geometry(torch.load(maps, map_location="cpu", weights_only=True), 10000)
    result["maps_sha256"] = hashlib.sha256(maps.read_bytes()).hexdigest()
    result["recount"] = tally(ROOT, Path("runs/calibration"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print("Verified", len(result["recount"]), "arms. Saved", args.out)


if __name__ == "__main__":
    main()
