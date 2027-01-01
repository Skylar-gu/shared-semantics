"""Recount English, French and Mandarin factorial trials from the raw JSON, independently of the runner."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ARMS = ("clean", "en", "fr", "zh", "fixed", "same", "random")
FACTORS = ("moved", "stationary", "observer", "shared")
QUERIES = ("observer", "unrelated")
RENAME = {4: 0, 5: 3, 6: 16, 7: 1}
PEARL = {"en": "the pearl", "fr": "la perle", "zh": "珍珠"}
AXES = {
    "en": "153383c7b5cab94f28584114021eddcc01b968b9dbe0bc6d78b1e9e51a758286",
    "fr": "9abd7e47454fd188d1ae26cab3b6bef09d3c33ed0b5013289f1932a23b283e97",
    "zh": "815415951c83de5c4f4733e5f86c3a6e1a1c83db1fedced8fb968fd762358ef2",
}
PARENT = "09948ebcdc8f646ec3d58903516af1f896cfd21dfefaef6def49aefa7249acfc"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(binary):
    return hashlib.sha256(binary).hexdigest()


def digest(data):
    return sha(json.dumps(data, sort_keys=True).encode())


def read(path):
    return json.loads(path.read_text())


def key(row):
    return row["world_id"], row["visible"], row["query"]


def vocabulary(originals, original, target):
    """Read each archived translation by role ID. The pearl is new."""
    names, objects = {}, {16: PEARL[target]}
    for w in originals[:48]:
        r = original[w["world_id"], False, "observer"]
        require(r["language"] == target, "Wrong parent translation")
        for field, index in zip(("first", "second"), w["mention_order"], strict=True):
            token = r["text"][slice(*r["spans"][field])]
            require(
                names.setdefault(w["agents"][index], token) == token,
                "Inconsistent name",
            )
        for j, index in enumerate(w["objects"]):
            token = r["text"][slice(*r["spans"][f"obj{j}"])]
            require(objects.setdefault(index, token) == token, "Inconsistent noun")
    return names, objects


def expected_text(original, objects, person, dest):
    """Substitute only the requested fields in the archived target text."""
    text = original["text"]
    a, b = original["spans"]["destination"]
    options = {
        c: label
        for c, label in (x.split(": ", 1) for x in text.splitlines()[-1].split("   "))
    }
    code = next(c for c, i in original["code_to_index"].items() if i == dest)
    answer = text[:a] + options[code] + text[b:]
    for field, replacement in (*objects.items(), ("observer", person)):
        if replacement is not None:
            answer = answer.replace(text[slice(*original["spans"][field])], replacement)
    return answer


def panel_check(panel, parent, target="fr"):
    worlds, links, prompts = panel
    originals, donors, original_rows = parent
    original = {key(r): r for r in original_rows}
    people, items = vocabulary(originals, original, target)
    by_id = {w["world_id"]: w for w in worlds}
    indexed = {key(r): r for r in prompts}
    require(
        len(by_id) == len(links) == len(worlds) == 768
        and len(indexed) == len(prompts) == 3072
        and len({r["text"] for r in prompts}) == 3072,
        "Missing or duplicate panels",
    )
    overlap = 0
    for i, factors in product(range(48, 96), product((False, True), repeat=4)):
        moved, stationary, name, shared = factors
        p = originals[i]
        pid = f"pictured-dev-93-recipient-{i:03d}"
        wid = pid + "-bind-" + "".join(str(int(x)) for x in factors)
        require(
            p["world_id"] == pid
            and wid in by_id
            and links.get(wid) == donors[pid] == pid.replace("recipient", "donor"),
            "Invalid donor or parent",
        )
        w = by_id[wid]
        require(
            w["parent"] == pid
            and w["factors"] == dict(zip(FACTORS, factors, strict=True)),
            "Factor mismatch",
        )
        (e,) = p["variants"]["0"]["events"]
        m, o = e["mover"], e["object"]
        origin, other = p["initial"][o], p["initial"][1 - o]
        dest = other if shared else next(k for k in range(3) if k not in p["initial"])
        fields = {}
        nouns = p["objects"].copy()
        for j, renamed in ((o, moved), (1 - o, stationary)):
            if renamed:
                nouns[j] = RENAME[nouns[j]]
                fields[f"obj{j}"] = items[nouns[j]]
        names = p["agents"].copy()
        person = people[names[1 - m] - 4] if name else None
        if name:
            names[1 - m] -= 4
        require(w["objects"] == nouns and w["agents"] == names, "Invalid substitution")
        for field in (
            "codes",
            "choice_order",
            "initial",
            "locations",
            "mention_order",
            "side",
            "seed",
            "split",
        ):
            require(w[field] == p[field], f"Unexpected {field} change")
        for visible, q in product((False, True), QUERIES):
            variant = w["variants"][str(int(visible))]
            require(
                variant["events"] == [{**e, "visible": visible, "destination": dest}],
                "Move mismatch",
            )
            loc = other if q == "unrelated" else (dest if visible else origin)
            r = indexed[wid, visible, q]
            old = original[pid, visible, q]
            require(
                r["language"] == old["language"] == target
                and r["render_id"] == f"{wid}-{target}-{q}-{int(visible)}",
                "Incorrect target or render ID",
            )
            text = expected_text(old, fields, person, dest)
            overlap += int(text == old["text"])
            require(
                r["text"] == text and r["prompt_checksum"] == sha(text.encode()),
                "Prompt changed",
            )
            require(
                r["codes"] == old["codes"]
                and r["code_to_index"] == old["code_to_index"]
                and r["code_to_index"][r["gold"]] == loc == variant["answers"][q],
                "Invalid answer",
            )
    require(overlap == 192, "Incorrect number of anchors")
    return indexed, links


def choice(r):
    """Reconstruct first-max choice, gold margin and a top tie diagnostic."""
    vals = np.asarray(r["logits"], dtype=float)
    require(
        vals.shape == (3,) and np.isfinite(vals).all() and len(set(r["codes"])) == 3,
        "Invalid scores",
    )
    idx = r["codes"].index(r["gold"])
    pred = r["codes"][int(vals.argmax())]
    margin = vals[idx] - np.delete(vals, idx).max()
    require(
        pred == r["pred"]
        and (pred == r["gold"]) == r["correct"]
        and margin == r["margin"],
        "Bad saved choice or score",
    )
    return pred, margin, np.count_nonzero(vals == vals.max()) > 1


def scores(rows, arm, prompts, links):
    indexed = {key(r): r for r in rows}
    require(
        len(rows) == len(indexed) and indexed.keys() == prompts.keys(),
        "Missing or duplicated result",
    )
    aligned = []
    for k in sorted(prompts):
        r, p = indexed[k], prompts[k]
        require(
            r["arm"] == arm
            and r["donor"] == links[k[0]]
            and all(r[s] == p[s] for s in ("prompt_checksum", "gold", "codes")),
            "Record mismatch",
        )
        aligned.append(r)
    pred, margin, tie = zip(*(choice(r) for r in aligned), strict=True)
    # In the canonical world × visibility × query ordering, reversing visibility
    # supplies the observer's counterfactual gold and preserves the control's.
    paired = np.asarray([r["gold"] for r in aligned]).reshape(-1, 2, 2)
    require(
        (paired[:, 0, 0] != paired[:, 1, 0]).all()
        and (paired[:, 0, 1] == paired[:, 1, 1]).all(),
        "Wrong paired labels",
    )
    cf = np.asarray(
        [
            p == g and not t
            for p, g, t in zip(pred, paired[:, ::-1, :].ravel(), tie, strict=True)
        ]
    )
    return aligned, tuple(
        np.asarray(seq).reshape(-1, 2, 2) for seq in (pred, margin, tie, cf)
    )


def projections(rows, arm, axes, before_reference, local_norm, target="fr"):
    for field in ("before", "shift", "norm"):
        x = np.asarray([r[field] for r in rows])
        require(
            np.isfinite(x).all() and np.array_equal(x[::2], x[1::2]),
            "Edit varies across questions",
        )
    before = np.asarray([r["before"] for r in rows[::2]])
    delta = np.asarray([r["shift"] for r in rows[::2]])
    norm = np.asarray([r["norm"] for r in rows[::2]])
    if before_reference is not None:
        np.testing.assert_array_equal(before, before_reference)
    if arm == "random":
        np.testing.assert_allclose(norm, local_norm, rtol=1e-4, atol=2e-4)
    else:
        if arm == "fixed":
            sign = np.array([-1 if r["visible"] else 1 for r in rows[::2]])
            expected = sign[:, None] * axes["fixed"].numpy()
        else:
            src = target if arm == "same" else arm
            donors = axes["projected"][f"donor-{src}"].numpy()
            expected = (
                np.stack(
                    [
                        donors[
                            int(r["donor"][-3:]),
                            int(r["visible"] if arm == "same" else not r["visible"]),
                        ]
                        for r in rows[::2]
                    ]
                )
                - before
            )
        np.testing.assert_allclose(delta, expected, rtol=1e-4, atol=2e-4)
        np.testing.assert_allclose(
            np.linalg.norm(expected, axis=1), norm, rtol=1e-4, atol=2e-4
        )
    return before, norm


def intersections(clean, donors, fixed):
    flips = donors != clean
    any_change = flips.any(0)
    agree = (donors == donors[0]).all(0)
    return {
        "changed_any": int(any_change.sum()),
        "changed_all": int(flips.all(0).sum()),
        "changed_all_same_letter": int((any_change & agree).sum()),
        "three_agree": int(agree.sum()),
        "four_agree": int((agree & (donors[0] == fixed)).sum()),
        "changed_all_four_same_letter": int(
            (any_change & agree & (donors[0] == fixed)).sum()
        ),
    }


def recount(data):
    clean, base, _, _ = data["clean"]
    print(
        "arm  observer_original_both  observer_original_strict  observer_ties  control_both  control_strict  control_ties  changed  lost  repaired  opposite_text_match  observer_cf_strict  observer_cf_both  observer_cf_with_stable_control"
    )
    for arm, (pred, margin, tie, cf) in data.items():
        valid = margin > 0
        ctrl = valid[:, :, 1]
        print(
            arm,
            *(
                n
                for k in (0, 1)
                for n in (
                    valid[:, :, k].all(1).sum(),
                    valid[:, :, k].sum(),
                    tie[:, :, k].sum(),
                )
            ),
            (pred[:, :, 1] != clean[:, :, 1]).sum(),
            ((base[:, :, 1] > 0) & ~ctrl).sum(),
            ((base[:, :, 1] <= 0) & ctrl).sum(),
            (pred[:, :, 1] == clean[:, ::-1, 1]).sum(),
            cf[:, :, 0].sum(),
            cf[:, :, 0].all(1).sum(),
            (cf[:, :, 0] & (pred[:, :, 1] == clean[:, :, 1])).sum(),
        )
    donors = np.stack([data[a][0][:, :, 1] for a in ("en", "fr", "zh")])
    for label, idx in (
        ("all", slice(None)),
        ("empty", slice(0, None, 2)),
        ("shared", slice(1, None, 2)),
    ):
        print(
            label,
            intersections(
                clean[idx, :, 1], donors[:, idx], data["fixed"][0][idx, :, 1]
            ),
        )


def audit(run, parent):
    manifest = read(run / "manifest.json")
    target = manifest.get("target", "fr")
    require(target in AXES, "Unknown recipient language")
    axis_path = parent / f"{target}-axes.pt"
    panel_name = f"recipient-{target}"
    status = read(run / "status.json")
    require(
        status["complete"]
        and status["manifest"] == digest(manifest)
        and status["rows"] == 21504,
        "Incomplete run",
    )
    require(
        manifest["layer"] == 20
        and manifest["seed"] == 93
        and manifest["arms"] == list(ARMS),
        "Wrong design",
    )
    require(
        sha((parent / "manifest.json").read_bytes()) == manifest["parent"] == PARENT
        and sha(axis_path.read_bytes()) == manifest["axes"] == AXES[target],
        "Parent changed",
    )
    panel = read(run / "panel.json")
    old = read(parent / f"{panel_name}-panel.json")
    require(
        digest(panel) == manifest["panels"]
        and digest(old) == read(parent / "manifest.json")["panels"][panel_name],
        "Panel hash mismatch",
    )
    prompts, links = panel_check(panel, old, target)
    axes = torch.load(axis_path, weights_only=True, map_location="cpu")
    require(
        axes["recipient"] == target and set(axes["sources"]) == set(AXES) - {target},
        "Incorrect axes or fit languages",
    )
    parquet = pq.read_table(run / "predictions.parquet").to_pylist()
    require(len(parquet) == status["rows"], "Wrong parquet length")
    data = {}
    ref = local_norm = None
    for i, arm in enumerate(ARMS):
        path = run / f"{arm}.json"
        require(status["hashes"][arm] == sha(path.read_bytes()), "Shard hash mismatch")
        rows = read(path)
        for raw, saved in zip(rows, parquet[i * 3072 : (i + 1) * 3072], strict=True):
            require(
                {"before": None, "shift": None, "norm": None, **raw} == saved,
                "Parquet differs from JSON",
            )
        ordered, data[arm] = scores(rows, arm, prompts, links)
        if arm != "clean":
            ref, norm = projections(ordered, arm, axes, ref, local_norm, target)
            if arm == target:
                local_norm = norm
    print(
        f"Verified 21504 records, 768 observer pairs and 1536 control attempts per arm ({target})"
    )
    recount(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--parent", type=Path, default=Path("runs/qwen-holdout-a100-v1")
    )
    args = parser.parse_args()
    audit(args.run, args.parent)
