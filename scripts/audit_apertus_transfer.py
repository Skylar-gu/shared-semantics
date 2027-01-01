"""Recount Apertus one-witness qualification from logits without project imports.

Run with uv run --frozen python scripts/audit_apertus_transfer.py runs/transfer-15000
or specify multiple run folders. The default checks every transfer-<age> folder.
A recipient's idx denotes the suffix of its donor's world_id, *not* the donor's
own idx. The two visibility states, four questions and both languages stay linked.
"""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

LANGS = ("en", "fr")
QUESTIONS = ("observer", "mover", "physical", "original_mover")
ARMS = ("swap", "same", "random", "reverse")
KEY = ["split", "source", "target", "basis", "arm"]
ORDER = np.random.default_rng(31).permutation(96)
DRAWS = np.random.default_rng(31).multinomial(96, [1 / 96] * 96, 5000)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def verify_question_invariance(before, requested, *, additive):
    """Only additive arms may carry query-specific rounding in the initial state."""
    values = requested - before if additive else requested
    expected = values[:, :, :1, :].repeat(4, axis=2)
    if additive:
        np.testing.assert_allclose(values, expected, rtol=0, atol=3e-5)
    else:
        np.testing.assert_array_equal(values, expected)


def read(path, panel, lang, split, donor=False, *, additive=False):
    """Align raw rows independently of storage order, then score both colors."""
    queries = QUESTIONS[:1] if donor else QUESTIONS
    label = split + ("_donor" if donor else "")
    keys = [
        (f"simple-{label}-{i:03d}", v, q)
        for i, v, q in product(range(96), [False, True], queries)
    ]
    prompts = {(p["world_id"], p["visible"], p["query"]): p for p in panel}
    if set(prompts) != set(keys) or len(keys) != len(panel):
        raise ValueError(f"{path}: incomplete or duplicate panel")
    raw = pd.read_parquet(path)
    if len(raw) != len(keys) or raw.render_id.duplicated().any():
        raise ValueError(f"{path}: incorrect row count or repeated prompts")
    raw = raw.set_index(["world_id", "visible", "query"]).loc[keys]
    rows = [prompts[k] for k in keys]
    codes = rows[0]["codes"]
    gold = []
    for (wid, v, q), p in zip(keys, rows, strict=True):
        dst = int(wid[-3:]) % 2
        choice = dst ^ int(q == "observer" and not v)
        if (
            p["language"] != lang
            or p["split"] != label
            or p["physical"] != dst
            or p["idx"] != ORDER[int(wid[-3:])]
            or p["codes"] != codes
            or p["gold"] != codes[choice]
            or p["prompt_checksum"] != hashlib.sha256(p["text"].encode()).hexdigest()
            or p["render_id"] != f"{wid}-{lang}-{int(v)}-{q}"
        ):
            raise ValueError(f"{path}: unexpected world, permutation or label {wid}")
        gold.append(choice)
    for k in ("physical", "gold", "idx", "render_id", "prompt_checksum"):
        np.testing.assert_array_equal(
            raw[k].to_numpy(), [p[k] for p in rows], err_msg=f"{path}: {k}"
        )
    gold = np.array(gold)
    logits = np.stack(raw.logits)
    probs = np.stack(raw.probabilities)
    if (
        logits.shape != (len(keys), 2)
        or not np.isfinite(logits).all()
        or not np.isfinite(probs).all()
    ):
        raise ValueError(f"{path}: invalid color scores")
    margin = (logits[:, 0] - logits[:, 1]) * (1 - 2 * gold)
    pred = np.argmax(logits, axis=1)
    np.testing.assert_allclose(raw.margin, margin)
    np.testing.assert_array_equal(raw.pred, np.array(codes)[pred])
    np.testing.assert_array_equal(raw.correct, pred == gold)
    outside = np.maximum(0, 1 - probs.sum(axis=1))
    np.testing.assert_allclose(raw.outside, outside, atol=1e-7)
    if donor:
        return (margin > 0).reshape(96, 2).all(axis=1)
    top = raw.top.to_numpy() == [
        p["code_ids"][j] for p, j in zip(rows, gold, strict=True)
    ]
    np.testing.assert_array_equal(raw.top_correct, top)
    result = {
        k: a.reshape(96, 2, 4)
        for k, a in [
            ("correct", margin > 0),
            ("pred", pred),
            ("margin", margin),
            ("top", top),
            ("outside", outside),
        ]
    }
    result["norm"] = raw.norm.mean()
    for col in ("before", "requested", "after"):
        coords = np.stack(raw[col]).reshape(96, 2, 4, 4)
        if not np.isfinite(coords).all():
            raise ValueError(f"{path}: nonfinite {col} projection")
        # A query cannot affect the earlier donor request.
        if col == "requested":
            verify_question_invariance(result["before"], coords, additive=additive)
        result[col] = coords
    return result


def recount(clean, edited, valid):
    obs = clean["correct"][:, :, 0]
    paired = obs.all(1)
    eligible = obs & valid[ORDER, None]
    margin = edited["margin"][:, :, 0]
    flipped = margin < 0
    hits = flipped & eligible
    stable = edited["pred"] == clean["pred"]
    physical = clean["correct"][:, :, 2].sum()
    delta = clean["margin"][:, :, 0] - margin
    out = {
        "n": obs.size,
        "pairs": len(paired),
        "paired": paired.sum(),
        "observer": obs.sum(),
        "physical_correct": physical,
        "mover_correct": clean["correct"][:, :, 1].sum(),
        "competent": obs.sum() >= 154 and physical >= 154 and paired.sum() >= 72,
        "donors": valid.sum(),
        "eligible": eligible.sum(),
        "wins": hits.sum(),
        "all_hits": flipped.sum(),
        "ties": ((margin == 0) & eligible).sum(),
        "paired_hits": (flipped & paired[:, None]).sum(),
        "switches": (flipped & obs).sum(),
        "joint": (hits & stable[:, :, 1:3].all(2)).sum(),
        "add_n": eligible[:, 0].sum(),
        "remove_n": eligible[:, 1].sum(),
        "add": hits[:, 0].sum(),
        "remove": hits[:, 1].sum(),
        "margin_shift": delta[eligible].mean() if eligible.any() else np.nan,
        "outside": edited["outside"][:, :, 0].mean(),
        "top_correct": edited["top"][:, :, 0].sum(),
        "norm": edited["norm"],
    }
    out.update({q + "_stable": stable[:, :, i].sum() for i, q in enumerate(QUESTIONS)})
    return out, eligible, hits


def certify(counts, mask, outcomes, reference):
    x = counts["swap"]
    x["pass_screen"] = False
    if not mask.any():
        return
    n = DRAWS @ mask.sum(1)
    rates = {k: (DRAWS @ a.sum(1)) / np.maximum(n, 1) for k, a in outcomes.items()}
    x["iia_low"], x["iia_high"] = np.percentile(rates["swap"], [2.5, 97.5])
    x["sham_lower"] = np.percentile(
        rates["swap"] - np.maximum(rates["reverse"], rates["random"]), 2.5
    )
    if reference is not None:
        local_mask, local_hits = reference
        np.testing.assert_array_equal(local_mask, mask)
        x["gap"] = (local_hits.sum() - outcomes["swap"].sum()) / mask.sum()
        diff = (DRAWS @ local_hits.sum(1)) / np.maximum(n, 1) - rates["swap"]
        x["gap_lower"], x["gap_upper"] = np.percentile(diff, [5, 95])
    x["pass_screen"] = bool(
        x["competent"]
        and x["add"]
        and x["remove"]
        and x["wins"] >= 0.7 * x["eligible"]
        and all(x[q + "_stable"] >= 173 for q in ["mover", "physical"])
        and counts["same"]["observer_stable"] >= 173
        and x["wins"] - max(counts[k]["wins"] for k in ["random", "reverse"])
        >= 0.3 * x["eligible"]
        and x["sham_lower"] > 0
        and x.get("gap_upper", 0) <= 0.10
    )


def desired(donor, fitting, src, tgt, basis):
    """Recover the requested donor independently from each logged projection."""
    axis = "en" if basis == "native" else src
    values = donor[src][axis].double().numpy()
    if basis == "mapped":
        x, y = [fitting[s].double().numpy() for s in (src, tgt)]
        product_matrix = (x - x.mean(0)).T @ (y - y.mean(0))
        left, _, right = np.linalg.svd(product_matrix)
        values = (values - x.mean(0)) @ left @ right + y.mean(0)
    return values.reshape(96, 2, 4)[ORDER, ::-1]


def audit(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    status = json.loads((folder / "status.json").read_text())
    panels = json.loads((folder / "panels.json").read_text())
    if (
        not status["complete"]
        or status["manifest"] != digest(manifest)
        or manifest["panel_hash"] != digest(panels)
        or manifest["block"] != 7
        or manifest["seed"] != 31
    ):
        raise ValueError(f"{folder}: incomplete run or mismatched manifest")
    reported = pd.read_csv(folder / "qualification.csv", dtype={"age": str}).set_index(
        KEY
    )
    state = torch.load(folder / "coordinates.pt", map_location="cpu", weights_only=True)
    for axis in state["axes"].values():
        np.testing.assert_allclose(
            np.linalg.norm(axis.numpy(), axis=1), np.ones(4), atol=1e-5
        )
    expected = {}
    paths = set()
    passed = {}
    residuals = {arm: [] for arm in ARMS}
    for split in ("select", "check"):
        donors = torch.load(
            folder / f"{split}-donors.pt", map_location="cpu", weights_only=True
        )
        valid = np.ones(96, dtype=bool)
        clean = {}
        local = {}
        for lang in LANGS:
            name = f"{split}-{lang}-donors.parquet"
            paths.add(name)
            donor = panels[lang][split + "_donor"]
            if [(p["world_id"], p["visible"]) for p in donor] != [
                (f"simple-{split}_donor-{i:03d}", v)
                for i, v in product(range(96), [False, True])
            ]:
                raise ValueError("Donor coordinates out of order")
            if set(donor[0]["codes"]) & set(panels[lang][split][0]["codes"]):
                raise ValueError("Overlapping answers")
            valid &= read(folder / name, donor, lang, split, True)
            name = f"{split}-{lang}-local-clean.parquet"
            paths.add(name)
            data = read(folder / name, panels[lang][split], lang, split)
            np.testing.assert_array_equal(data["before"], data["after"])
            np.testing.assert_equal(data["norm"], 0)
            np.testing.assert_array_equal(
                data["requested"][:, :, 0],
                desired(donors, state["map"], lang, lang, "local"),
            )
            clean[lang] = data
        for src, tgt, basis in [
            ("en", "en", "local"),
            ("fr", "fr", "local"),
            ("fr", "fr", "native"),
            ("en", "fr", "native"),
            ("fr", "en", "native"),
            ("en", "fr", "mapped"),
            ("fr", "en", "mapped"),
        ]:
            base = clean[tgt]
            ref = None
            counts = {}
            if src == tgt:
                row, _, _ = recount(base, base, valid)
                if basis == "local":
                    expected[split, src, tgt, basis, "clean"] = row
                if not row["competent"]:
                    continue
                prefix = f"{split}-{tgt}-{basis}"
            else:
                fr = "native" if basis == "native" else "local"
                if not all(
                    passed.get((s, lang, b), False)
                    for s in {"select", split}
                    for lang, b in [("en", "local"), ("fr", fr)]
                ):
                    continue
                ref = local[tgt, fr if tgt == "fr" else "local"]
                prefix = f"{split}-{src}-{tgt}-{basis}"
            outcomes = {}
            for arm in ARMS:
                name = f"{prefix}-{arm}.parquet"
                paths.add(name)
                data = read(folder / name, panels[tgt][split], tgt, split)
                if arm == "swap":
                    requested = data["requested"]
                    before = data["before"]
                    if basis != "native" or tgt == "en":
                        np.testing.assert_array_equal(before, base["before"])
                    np.testing.assert_allclose(
                        requested[:, :, 0],
                        desired(donors, state["map"], src, tgt, basis),
                        rtol=3e-4 if basis == "mapped" else 0,
                        atol=1e-3 if basis == "mapped" else 0,
                    )
                else:
                    np.testing.assert_array_equal(data["before"], before)
                    np.testing.assert_array_equal(
                        data["requested"],
                        requested[:, ::-1] if arm == "same" else requested,
                    )
                # Preserve the measured BF16 discrepancy. A random orthogonal
                # edit should leave the four original projections unchanged.
                delta = data["requested"] - before
                gain = {"same": 1, "swap": 1, "reverse": -1, "random": 0}[arm]
                error = data["after"] - before - gain * delta
                residuals[arm].append(
                    np.linalg.norm(error) / max(np.linalg.norm(delta), 1e-12)
                )
                row, mask, outcomes[arm] = recount(base, data, valid)
                expected[split, src, tgt, basis, arm] = counts[arm] = row
            certify(counts, mask, outcomes, ref)
            if src == tgt:
                local[tgt, basis] = (mask, outcomes["swap"])
                passed[split, tgt, basis] = counts["swap"]["pass_screen"]
    if paths != {p.name for p in folder.glob("*.parquet")}:
        raise ValueError(
            f"{folder}: unexpected raw files {paths ^ {p.name for p in folder.glob('*.parquet')}}"
        )
    if len(reported) != len(expected) or set(reported.index) != set(expected):
        raise ValueError(f"{folder}: missing or extra qualification rows")
    for key, row in expected.items():
        row["age"] = str(manifest["age"])
        actual = reported.loc[key]
        for k in set(row) | set(actual.dropna().index):
            a = actual[k]
            b = row[k]
            if isinstance(b, (str, bool, np.bool_)):
                if a != b:
                    raise ValueError(f"{folder} {key} {k}: {a} != {b}")
            else:
                np.testing.assert_allclose(
                    a, b, rtol=1e-7, atol=1e-8, err_msg=f"{folder} {key} {k}"
                )
    print(
        f"{folder}: verified {len(expected)} rows, {len(paths)} raw files", flush=True
    )
    if residuals["swap"]:
        print(
            "Maximum relative projection errors",
            {k: float(max(v)) for k, v in residuals.items()},
            flush=True,
        )
    return manifest["panel_hash"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    args = parser.parse_args()
    folders = args.folders or sorted(Path("runs").glob("transfer-[0-9]*"))
    if not folders:
        parser.error("No transfer runs found")
    if len({audit(folder) for folder in folders}) != 1:
        raise ValueError("Ages used different panels")
