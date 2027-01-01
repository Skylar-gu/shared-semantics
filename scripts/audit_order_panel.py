"""Recount six option orders from the archived JSON and one frozen edit table."""

import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np
import torch
from audit_binding_raw import AXES, PARENT, choice, digest, key, read, require, sha
from qwen_holdout_split import failures

ORDERS = tuple(permutations(range(3)))
ARMS = ("clean", "common", "local")
CONTROLS = ("same", "random", "reverse")
QUESTIONS = ("observer", "unrelated", "physical", "mover")
GAIN = 1.4209741353988647
# Digest of {side: [worlds, links]} from the original Mandarin gain study.
LAYOUTS = "4ec624545ddf54bd5e1e80aee11e24b7920039c27e073d2cb9f7d82115a9719b"
MANDARIN = "4017c9882d589589f4dfaf2b0c3b17f30ed11bdc876df1ac72542f93d3b31f51"
BOXES = {
    "en": [
        "the box marked with a " + s
        for s in ["star", "moon", "sun", "tree", "fish", "bird"]
    ],
    "fr": [
        "la boîte marquée d’" + s
        for s in (
            "une étoile",
            "une lune",
            "un soleil",
            "un arbre",
            "un poisson",
            "un oiseau",
        )
    ],
    "zh": [f"画着{s}的盒子" for s in ["星星", "月亮", "太阳", "树", "鱼", "鸟"]],
}
CUE = {
    "en": ("did not see", "saw"),
    "fr": ("n’a pas vu", "a vu"),
    "zh": ("没有看见", "看见了"),
}


def reordered_hash(row, order):
    """Permute complete letter/box pairs, never reorder the scoring codebook."""
    stem, choices = row["text"].rsplit("\n", 1)
    labels = dict(option.split(": ", 1) for option in choices.split("   "))
    require(
        tuple(order) in ORDERS and list(labels) == row["codes"], "Bad original order"
    )
    parts = [f"{c}: {labels[c]}" for c in row["codes"]]
    return sha((stem + "\n" + "   ".join(parts[j] for j in order)).encode())


def check_prompt(r, w, visible, q, lang, vocab):
    require(
        key(r) == (w["world_id"], visible, q)
        and r["language"] == lang
        and r["render_id"] == f"{w['world_id']}-{lang}-{q}-{int(visible)}",
        "Mismatched prompt",
    )
    (move,) = w["variants"][str(int(visible))]["events"]
    o, m, d = move["object"], move["mover"], move["destination"]
    loc = (
        w["initial"][1 - o]
        if q == "unrelated"
        else (w["initial"][o] if q == "observer" and not visible else d)
    )
    mapping = dict(zip(w["codes"], w["choice_order"], strict=True))
    require(
        r["codes"] == w["codes"]
        and r["code_to_index"] == mapping
        and mapping[r["gold"]] == loc,
        "Invalid physical answer",
    )
    # Qwen's standalone ASCII codes S through X have token IDs 50 through 55.
    require(
        r["code_ids"] == [ord(c) - 33 for c in r["codes"]], "Incorrect answer tokens"
    )
    boxes = [BOXES[lang][i] for i in w["locations"]]
    labels = "   ".join(f"{letter}: {boxes[k]}" for letter, k in mapping.items())
    require(
        r["text"].splitlines()[-1] == labels
        and sha(r["text"].encode()) == r["prompt_checksum"],
        "Altered option or prompt",
    )
    spans = {s: r["text"][slice(*idx)] for s, idx in r["spans"].items()}
    require(
        spans["loc0"] == boxes[w["initial"][0]]
        and spans["loc1"] == boxes[w["initial"][1]]
        and spans["destination"] == boxes[d]
        and spans["visibility"] == CUE[lang][int(visible)],
        "Incorrect location or access",
    )
    for j in range(2):
        noun = spans[f"obj{j}"]
        name = spans[("first", "second")[w["mention_order"].index(j)]]
        require(
            vocab["objects"].setdefault(w["objects"][j], noun) == noun
            and vocab["agents"].setdefault(w["agents"][j], name) == name,
            "Inconsistent payload",
        )
    require(
        spans["object"] == spans[f"obj{o}"]
        and spans["item"] == spans[f"obj{1 - o if q == 'unrelated' else o}"],
        "Wrong object",
    )
    require(
        spans["observer"] == vocab["agents"][w["agents"][1 - m]]
        and spans["mover"] == vocab["agents"][w["agents"][m]],
        "Wrong roles",
    )
    if q != "physical":
        require(
            spans["agent"] == spans["mover" if q == "mover" else "observer"],
            "Wrong question agent",
        )


def check_panel(panels, lang):
    require(
        digest({s: x[:2] for s, x in panels.items()}) == LAYOUTS,
        "Changed layouts or donor assignments",
    )
    if lang == "zh":
        require(digest(panels) == MANDARIN, "Archived Mandarin panel changed")
    vocab = {"agents": {}, "objects": {}}
    for side, questions in (("donor", QUESTIONS[:1]), ("recipient", QUESTIONS)):
        worlds, _, rows = panels[side]
        prefix = {}
        for r, (w, v, q) in zip(
            rows, product(worlds, (False, True), questions), strict=True
        ):
            check_prompt(r, w, v, q, lang, vocab)
            stop = r["positions"]["event_end"] + 1
            positions = tuple(
                r["positions"][f"clause_{i}"] for i in range(5 if lang == "fr" else 4)
            )
            pair = (r["ids"][:stop], positions)
            require(
                prefix.setdefault((w["world_id"], v), pair) == pair,
                "Different edit prefix",
            )
    require(
        all(len(set(table.values())) == 16 for table in vocab.values()),
        "Repeated identities",
    )
    hashes = [
        [reordered_hash(r, order) for r in panels["recipient"][2]] for order in ORDERS
    ]
    require(len({h for order in hashes for h in order}) == 4608, "Repeated prompt")
    return hashes


def check_edits(edits, common, gain):
    """One precomputed shift per layout and access state is shared by all orders."""
    values = edits["values"]
    r, d = (np.asarray(values[k]) for k in ("recipient", "donor"))
    require(
        r.shape == d.shape == (96, 2, 4)
        and np.isfinite(r).all()
        and np.isfinite(d).all(),
        "Invalid projections",
    )
    opposite = gain * (d[:, ::-1] - r)
    same = gain * (d - r)
    common_dx = np.broadcast_to(np.array([1, -1])[:, None] * common, r.shape)
    expected = {
        "clean": np.zeros_like(r),
        "common": common_dx,
        "local": opposite,
        "reverse": -opposite,
        "same": same,
        "random": opposite,
    }
    require(
        set(edits["shifts"]) == set(edits["norm"]) == set(expected), "Missing edit arms"
    )
    for arm, wanted in expected.items():
        shift = np.asarray(edits["shifts"][arm])
        norm = np.asarray(edits["norm"][arm])
        require(
            shift.shape == (192, 4)
            and norm.shape == (192,)
            and np.isfinite(shift).all()
            and np.isfinite(norm).all(),
            "Unexpected per-order or nonfinite edit",
        )
        np.testing.assert_allclose(
            norm, np.linalg.norm(wanted, axis=-1).ravel(), rtol=1e-4, atol=4e-4
        )
        if arm == "random":
            require(
                (np.linalg.norm(shift, axis=-1) <= norm + 4e-4).all()
                and not np.allclose(shift, wanted.reshape(192, 4)),
                "Invalid random control",
            )
        else:
            np.testing.assert_allclose(
                shift, wanted.reshape(192, 4), rtol=1e-4, atol=4e-4
            )


def decode(records, prompts, hashes=None):
    """Gold and tie order refer to the unchanged physical codebook."""
    data = []
    for i, (r, p) in enumerate(zip(records, prompts, strict=True)):
        if hashes is None:
            require(
                key(r) == key(p)
                and r["render_id"] == p["render_id"]
                and r["codes"] == p["codes"]
                and r["gold"] == p["gold"],
                "Incorrect donor",
            )
        else:
            require(
                r["id"] == p["render_id"] and r["hash"] == hashes[i],
                "Wrong permutation or prompt",
            )
        pred, margin, tie = choice({**r, "codes": p["codes"], "gold": p["gold"]})
        data.append(
            (
                p["code_to_index"][pred],
                p["code_to_index"][p["gold"]],
                margin > 0,
                tie,
                r["top"],
            )
        )
    shape = (96, 2, 1 if hashes is None else 4)
    boxes, gold, valid, ties, top = (
        np.asarray(col).reshape(shape) for col in zip(*data, strict=True)
    )
    return {
        "pred": boxes,
        "correct": valid,
        "tie": ties,
        "cf": (boxes == gold[:, ::-1]) & ~ties,
        "top": top,
    }


def metrics(clean, arm, donor_ok):
    eligible = clean["correct"][:, :, 0] & donor_ok[:, None]
    stable = arm["pred"] == clean["pred"]
    ctrl = stable[:, :, 1]
    obs = arm["cf"][:, :, 0]
    return {
        "original_both": arm["correct"][:, :, 0].all(1).sum(),
        "original_correct": arm["correct"][:, :, 0].sum(),
        "cf_both": obs.all(1).sum(),
        "cf_strict": obs.sum(),
        "eligible": eligible.sum(),
        "cf_eligible": (obs & eligible).sum(),
        "joint_eligible": (obs & eligible & stable[:, :, 1:].all(2)).sum(),
        "obs_ties": arm["tie"][:, :, 0].sum(),
        "control_changes": (~ctrl).sum(),
        "without_ties": (~ctrl & ~arm["tie"][:, :, 1] & ~clean["tie"][:, :, 1]).sum(),
        "control_ties": arm["tie"][:, :, 1].sum(),
        "lost": (clean["correct"][:, :, 1] & ~arm["correct"][:, :, 1]).sum(),
        "repaired": (~clean["correct"][:, :, 1] & arm["correct"][:, :, 1]).sum(),
        "physical_stable": stable[:, :, 2].sum(),
        "mover_stable": stable[:, :, 3].sum(),
    }


def local_gate(data, ok, donor_tokens, idx, lang):
    clean = data["clean"]["correct"][idx]
    mask = clean[:, :, 0] & ok[idx, None]
    draws = np.random.default_rng(93).multinomial(48, [1 / 48] * 48, 5000)
    n = draws @ mask.sum(1)
    valid = n > 0
    hits = {k: data[k]["cf"][idx, :, 0] & mask for k in ("local", "reverse", "random")}
    rates = {k: (draws @ h.sum(1))[valid] / n[valid] for k, h in hits.items()}
    contrast = rates["local"] - np.maximum(rates["reverse"], rates["random"])
    stable = data["local"]["pred"][idx] == data["clean"]["pred"][idx]
    wins = hits["local"]
    counts = {
        "source": lang,
        "target": lang,
        "observer_clean": clean[:, :, 0].sum(),
        "physical_clean": clean[:, :, 2].sum(),
        "clean_pairs": clean[:, :, 0].all(1).sum(),
        "eligible": mask.sum(),
        "wins": wins.sum(),
        "add": wins[:, 0].sum(),
        "remove": wins[:, 1].sum(),
        "unrelated_stable": stable[:, :, 1].sum(),
        "physical_stable": stable[:, :, 2].sum(),
        "mover_stable": stable[:, :, 3].sum(),
        "same_stable": (
            data["same"]["pred"][idx, :, 0] == data["clean"]["pred"][idx, :, 0]
        ).sum(),
        "donor_copy": (data["local"]["top"][idx, :, 0] == donor_tokens[idx]).sum(),
        "lead": wins.sum() - max(hits["random"].sum(), hits["reverse"].sum()),
        "sham_lower": float(np.quantile(contrast, 0.025)) if valid.any() else np.nan,
    }
    return counts, list(failures(counts))


def audit(run, parent):
    meta = read(run / "manifest.json")
    status = read(run / "status.json")
    lang = meta["lang"]
    gain = GAIN if lang == "zh" else 1.0
    require(
        lang in AXES
        and meta["gain"] == gain
        and meta["seed"] == 147
        and meta["layer"] == 20
        and meta["batch"] == 32
        and meta["orders"] == [list(o) for o in ORDERS],
        "Wrong gain or design",
    )
    require(
        sha((parent / "manifest.json").read_bytes()) == PARENT
        and read(parent / "manifest.json")["config"] == meta["config"],
        "Parent mismatch",
    )
    files = [
        f"{i}-{arm}.json" for i in range(6) for arm in (ARMS if i else ARMS + CONTROLS)
    ]
    require(
        status["complete"]
        and status["manifest"] == digest(meta)
        and set(status["hashes"])
        == set(files + ["panels.json", "donor.json", "edits.json"]),
        "Incomplete run",
    )
    for f, h in status["hashes"].items():
        require(sha((run / f).read_bytes()) == h, f"Changed {f}")
    for source, h in zip((lang, "zh"), meta["hashes"], strict=True):
        path = parent / f"{source}-axes.pt"
        require(sha(path.read_bytes()) == AXES[source] == h, "Incorrect chart")
        axes = torch.load(path, map_location="cpu", weights_only=True)
        require(
            axes["recipient"] == source
            and set(axes["sources"]) == set(AXES) - {source},
            "Wrong chart languages",
        )
    check_edits(read(run / "edits.json"), axes["fixed"].numpy(), gain)
    panels = read(run / "panels.json")
    require(digest(panels) == meta["panel"], "Panel hash mismatch")
    hashes = check_panel(panels, lang)
    donors = panels["donor"][2]
    donor = decode(read(run / "donor.json"), donors)
    ok = donor["correct"][:, :, 0].all(1)
    donor_tokens = np.array(
        [p["code_ids"][p["codes"].index(p["gold"])] for p in donors]
    ).reshape(96, 2)[:, ::-1]
    print(lang, "donor pairs", ok.sum(), "/96")
    for j in range(6):
        data = {}
        for arm in ARMS if j else ARMS + CONTROLS:
            data[arm] = decode(
                read(run / f"{j}-{arm}.json"), panels["recipient"][2], hashes[j]
            )
            table = metrics(data["clean"], data[arm], ok)
            if j == 0 and arm == "clean":
                print("order arm", *table)
            print(j, arm, *table.values())
        if j == 0:
            for label, idx in (("first", slice(0, 48)), ("second", slice(48, 96))):
                counts, miss = local_gate(data, ok, donor_tokens, idx, lang)
                print(
                    label,
                    "failed",
                    miss,
                    "counts",
                    {
                        k: int(v) if isinstance(v, np.integer) else v
                        for k, v in counts.items()
                    },
                )
    print(
        "Verified 16128 predictions and 192 donor answers. Each order has 96 changed pairs and 192 directed attempts per arm."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--parent", type=Path, default=Path("runs/qwen-holdout-a100-v1")
    )
    args = parser.parse_args()
    audit(args.run, args.parent)
