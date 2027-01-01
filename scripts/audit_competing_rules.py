"""Reconcile saved development scores and audit shortcut explanations on CPU."""

import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shared_computation.audit_controls import (
    compare_swap,
    crossfit_center,
    linked_overlap,
    paired_flags,
    paired_geometry,
    role_scores,
    verify_binary,
)

LABELS = {"en": [" red", " white"], "fr": [" rouge", " blanche"], "zh": ["红", "白"]}


def grid(d, keys, values):
    expected = pd.MultiIndex.from_product(values)
    index = pd.MultiIndex.from_frame(d[keys])
    if (
        not index.is_unique
        or len(index) != len(expected)
        or not index.isin(expected).all()
    ):
        raise ValueError(f"Unexpected cells for {keys}")


def swaps(root):
    folder = root / "part2-15t"
    archived = pd.read_csv(folder / "dev-edits.csv").set_index(["language", "arm"])
    ids = [f"p2-swap-dev-{i:03d}" for i in range(96)]
    for lang, labels in LABELS.items():
        tables = {}
        for arm in ["clean", "paired", "random"]:
            d = (
                pd.read_parquet(folder / f"dev-{lang}-{arm}.parquet")
                .set_index("render_id")
                .sort_index()
            )
            if not d.index.is_unique:
                raise ValueError("Duplicate swap prompt")
            d = d[d["query"].isin(["observer", "other"])]
            grid(
                d,
                ["world_id", "query", "last", "visible"],
                [ids, ["observer", "other"], [0, 1], [0, 1]],
            )
            idx = d.world_id.str[-3:].astype(int) % 2
            sees = d.visible == d["query"].eq("observer")
            target = np.where(sees, idx, 1 - idx)
            if (
                not d.language.eq(lang).all()
                or not d.gold.eq(np.asarray(labels)[target]).all()
            ):
                raise ValueError("Swap metadata mismatch")
            verify_binary(d, labels)
            tables[arm] = d
        base = tables["clean"]
        meta = ["world_id", "query", "last", "visible", "gold", "prompt_checksum"]
        for arm in ["paired", "random"]:
            if not base[meta].equals(tables[arm][meta]):
                raise ValueError("Unmatched prompts")
            base[arm] = tables[arm].margin
        for row in compare_swap(base):
            for arm in ["paired", "random"]:
                saved = archived.loc[lang, arm]
                if row["rule"] == "historical" and (
                    row[arm] != saved.wins
                    or row["n"] != saved.eligible
                    or row[arm + "_ties"] != saved.ties
                ):
                    raise ValueError("Cannot reproduce historical denominator")
                if row["rule"] == "all" and (
                    row[arm] != saved.all_wins or row["n"] != saved.n
                ):
                    raise ValueError("Cannot reproduce historical total")
            yield {"language": lang, **row}


def roles(root):
    raw = pd.read_parquet(root / "role-panel-15t-v1/raw.parquet")
    ids = [f"role-panel-dev-{i:03d}" for i in range(96)]
    for lang, word in product(LABELS, ["belief", "viewpoint"]):
        d = raw[(raw.language == lang) & (raw.wording == word)]
        grid(
            d,
            ["world_id", "query", "order", "access"],
            [ids, ["A", "B"], ["AB", "BA"], ["00", "01", "10", "11"]],
        )
        if not d.groupby("world_id").destination.nunique().eq(1).all():
            raise ValueError("Destination changed within a story")
        for r in role_scores(d, LABELS[lang]):
            yield {"language": lang, "wording": word, **r}


def geometry(root):
    folder = root / "pilot"
    worlds = json.loads((folder / "worlds.json").read_text())
    ids = [w["world_id"] for w in worlds]
    if ids != [f"pilot-30-1-{i:04d}" for i in range(96)]:
        raise ValueError("Wrong pilot partition")
    first = []
    for w in worlds:
        event = w["variants"]["0"]["events"][0]
        first.append(w["mention_order"][0] == event["mover"])
        for v in [0, 1]:
            row = w["variants"][str(v)]
            guess = event["destination"] if v else w["initial"][event["object"]]
            if guess != row["answers"]["observer"] or len(row["events"]) != 1:
                raise ValueError("Simple visibility shortcut failed")
    features = {}
    for path in sorted((folder / "features").glob("*.pt")):
        chunk = torch.load(path, map_location="cpu", weights_only=True)
        x = chunk["features"][
            :, chunk["layers"].index(20), chunk["sites"].index("event_end")
        ]
        for rid, vec in zip(chunk["ids"], x, strict=True):
            if rid in features:
                raise ValueError("Repeated pilot rendering")
            features[rid] = vec.double().numpy()
    if len(features) != 1152:
        raise ValueError("Incomplete pilot")
    original = pd.read_csv(root / "visibility-cosines-v1/cosines.csv")
    original = original[
        (original.panel == "pilot") & (original.site == "event_end")
    ].set_index(["a", "b"])
    for form in ["explicit", "paraphrase"]:
        vectors = {}
        for lang in LABELS:
            x = np.stack(
                [
                    [
                        features[f"{wid}-{lang}-{lang}-{form}-{v}-observer"]
                        for v in [0, 1]
                    ]
                    for wid in ids
                ]
            )
            vectors[lang] = paired_geometry(x, first)
        for a, b in combinations(LABELS, 2):
            for k in vectors[a]:
                u, v = vectors[a][k], vectors[b][k]
                l1, l2 = np.linalg.norm(u), np.linalg.norm(v)
                cosine = u @ v / (l1 * l2)
                if k == "visibility":
                    np.testing.assert_allclose(
                        cosine,
                        original.loc[(a + "-" + form, b + "-" + form), "cosine"],
                        atol=1e-8,
                    )
                yield {
                    "template": form,
                    "contrast": k,
                    "a": a,
                    "b": b,
                    "worlds": 96,
                    "mover_first": sum(first),
                    "cosine": cosine,
                    "norm_a": l1,
                    "norm_b": l2,
                }


def anchors(root):
    prior = pd.read_csv(root / "box-audit-anchors-v1/box.csv").set_index(
        ["age", "language", "form", "query"]
    )
    ids = [f"proposal-dev-{i:03d}" for i in range(96)]
    for age, name in [(210, "early"), (15000, "apertus")]:
        folder = root / ("proposal-" + name)
        answers = pd.DataFrame(
            [
                r
                for path in (folder / "answers").glob("*.json")
                for r in json.loads(path.read_text())
                if r["query"] == "observer" and r["template"] == "explicit"
            ]
        )
        for lang, labels in LABELS.items():
            d = answers[answers.language == lang].copy()
            grid(d, ["world_id", "visible"], [ids, [0, 1]])
            if not d.groupby("world_id").physical.nunique().eq(1).all():
                raise ValueError("Different destinations")
            verify_binary(d, labels)
            shortcut = np.where(d.visible, d.physical, 1 - d.physical)
            d["shortcut"] = d.gold.eq(np.asarray(labels)[shortcut])
            d["strict"] = d.margin > 0
            pairs = {
                k: int(paired_flags(d, ["world_id"], "visible", k).sum() // 2)
                for k in ["shortcut", "strict", "correct"]
            }
            prior_row = prior.loc[(age, lang, "explicit", "observer")]
            if (
                pairs["correct"] != prior_row.both
                or pairs["strict"] != prior_row.strict_both
                or pairs["shortcut"] != 96
            ):
                raise ValueError("Anchor disagreement")
            yield {
                "age": age,
                "language": lang,
                "changed_pairs": 96,
                "ties": d.margin.eq(0).sum(),
                **pairs,
            }


def threshold(root):
    for age, name in [(210, "early"), (15000, "apertus")]:
        folder = root / ("proposal-" + name)
        before = pd.read_csv(folder / "probe_table.csv").set_index(
            ["template", "method", "layer", "label"]
        )
        records = []
        x = []
        for path in sorted((folder / "activations").glob("*.pt")):
            shard = torch.load(path, weights_only=True, map_location="cpu")
            for r, state in zip(shard["records"], shard["features"], strict=True):
                if r["template"] == "explicit":
                    x.append(state[shard["layers"].index(15)].double().numpy())
                    records.append(r)
        d = pd.DataFrame(records)
        fit = d[d.split == "fit"]
        dev = d[d.split == "dev"]
        grid(
            fit,
            ["world_id", "language", "visible"],
            [[f"proposal-fit-{i:03d}" for i in range(96)], ["en"], [0, 1]],
        )
        grid(
            dev,
            ["world_id", "language", "visible"],
            [[f"proposal-dev-{i:03d}" for i in range(96)], LABELS, [0, 1]],
        )
        if (
            set(fit.text) & set(dev.text)
            or not d.observer.eq(np.where(d.visible, d.physical, 1 - d.physical)).all()
        ):
            raise ValueError("Invalid probe inputs")
        z = np.stack(x)
        z -= z[fit.index].mean(0)
        gram = z @ z[fit.index].T / np.mean(np.square(z[fit.index]).sum(1))
        for label in ["observer", "visible", "physical"]:
            y = d[label].astype(int).to_numpy()
            score = gram @ np.linalg.solve(
                gram[fit.index] + 0.1 * np.eye(len(fit)), 2 * y[fit.index] - 1
            )
            for lang in LABELS:
                g = dev[dev.language == lang].sort_values(["world_id", "visible"])
                scores = score[g.index]
                truth = y[g.index]
                folds = (g.world_id.str[-3:].astype(int) // 16) % 2
                centered = crossfit_center(scores, g.world_id, folds)
                signed = 2 * truth - 1
                fixed = int(((scores * signed) > 0).reshape(-1, 2).all(1).sum())
                archived = before.loc[
                    ("explicit", "activation", 15, label), lang + "_n_both_correct"
                ]
                if archived != fixed:
                    raise ValueError("Frozen decoder did not replicate")
                ranking = (
                    ((scores[1::2] - scores[::2]) * signed[1::2] > 0).sum()
                    if label != "physical"
                    else None
                )
                yield {
                    "age": age,
                    "target": lang,
                    "label": label,
                    "pairs": 96,
                    "changed": 0 if label == "physical" else 96,
                    "frozen": fixed,
                    "crossfit": int(
                        ((centered * signed) > 0).reshape(-1, 2).all(1).sum()
                    ),
                    "ordered": ranking,
                    "offset_0": scores[folds == 1].mean(),
                    "offset_1": scores[folds == 0].mean(),
                }


def reused(root):
    folder = root / "common-donor/predictions"
    for src, tgt in product(LABELS, repeat=2):
        if src == tgt:
            continue
        qualification = pd.DataFrame(
            json.loads((root / "calibration" / f"{tgt}_fresh.json").read_text())
        )
        data = pd.DataFrame(
            [
                r
                for path in sorted(folder.glob(f"{src}-{tgt}-opposite_*.json"))
                for r in json.loads(path.read_text())
            ]
        )
        ids = [f"dev-31-1-{32 * i + j:04d}" for i in range(7) for j in range(8)]
        for table in [data, qualification]:
            grid(
                table,
                ["world_id", "query", "visible"],
                [ids, ["observer", "physical", "mover", "unrelated"], [0, 1]],
            )
            if not table.language.eq(tgt).all():
                raise ValueError("Wrong recipient language")
        counts = linked_overlap(qualification, data)
        obs = data[data["query"] == "observer"]
        if not obs.gold.ne(obs.cf_gold).all():
            raise ValueError("Unchanged observer answer")

        def succeeded(scores, targets, options):
            x = np.stack(scores)
            if not np.isfinite(x).all():
                raise ValueError("Missing code scores")
            codes = np.stack(options)
            desired = codes == targets.to_numpy()[:, None]
            if not (desired.sum(1) == 1).all():
                raise ValueError("Unknown code")
            return x[desired] > np.where(desired, -np.inf, x).max(1)

        hits = succeeded(obs.logits, obs.cf_gold, obs.codes)
        clean = succeeded(obs.clean_logits, obs.gold, obs.codes)
        yield {
            "source": src,
            "target": tgt,
            **counts,
            "changed": len(obs),
            "all_strict": hits.sum(),
            "strict_changes": (hits & clean).sum(),
            "clean_strict": clean.sum(),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(exist_ok=False, parents=True)
    status = {
        "metrics": hashlib.sha256(
            Path("src/shared_computation/audit_controls.py").read_bytes()
        ).hexdigest(),
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "outputs": {},
    }
    for fn in [swaps, roles, geometry, anchors, threshold, reused]:
        data = pd.DataFrame(fn(Path("runs")))
        path = opt.out / (fn.__name__ + ".csv")
        data.to_csv(path, index=False)
        status["outputs"][fn.__name__] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(fn.__name__, len(data), flush=True)
    (opt.out / "status.json").write_text(
        json.dumps({**status, "complete": True}, indent=2)
    )
