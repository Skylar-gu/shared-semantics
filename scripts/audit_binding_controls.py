"""Rebuild six control texts from prior prompts and recount saved logits on CPU."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from audit_binding_raw import (
    AXES,
    PARENT,
    QUERIES,
    choice,
    digest,
    key,
    read,
    require,
    sha,
)

FORMS = ("base", "letters", "order", "facts", "empty_first", "empty_last")
ENDING = {"en": " was empty.", "fr": " était vide.", "zh": "是空的。"}
SHAPE = (6, 2, 48, 2, 2)


def options(parent, form, index):
    # Interleave two nontrivial permutations over consecutive layout indices.
    pos = (1, 2, 0) if index % 2 else (2, 0, 1)
    codes = list(parent["codes"])
    order = list(parent["choice_order"])
    if form in {"letters", "order"}:
        codes = [codes[i] for i in pos]
    if form == "order":
        order = [order[i] for i in pos]
    return codes, order


def reconstruct(old, form, spare, destination, codes, order):
    """Use archived spans and box labels only, independently of the new renderer."""
    lang = old["language"]
    text, choices = old["text"].rsplit("\n", 1)
    labels = {
        old["code_to_index"][c]: name
        for c, name in (p.split(": ", 1) for p in choices.split("   "))
    }
    spans = old["spans"]
    start, stop = spans["destination"]
    text = text[:start] + labels[destination] + text[stop:]
    if form == "facts":
        a, b = spans["obj0"][0], spans["loc0"][1]
        c, d = spans["obj1"][0], spans["loc1"][1]
        text = text[:a] + text[c:d] + text[b:c] + text[a:b] + text[d:]
    if form.startswith("empty_"):
        sentence = labels[spare][0].upper() + labels[spare][1:] + ENDING[lang]
        pad = "" if lang == "zh" else " "
        if form == "empty_first":
            instructions, body = text.split("\n", 1)
            text = instructions + "\n" + sentence + pad + body
        else:
            end = text.index("。" if lang == "zh" else ".", spans["loc1"][1]) + 1
            text = text[:end] + pad + sentence + text[end:]
    choices = "   ".join(f"{c}: {labels[i]}" for c, i in zip(codes, order, strict=True))
    return text + "\n" + choices


def check_panel(panel, parent, lang):
    worlds, links, texts = panel
    original, donors, prior = parent
    archived = {key(r): r for r in prior}
    by_id = {w["world_id"]: w for w in worlds}
    indexed = {key(r): r for r in texts}
    require(
        len(worlds) == len(links) == len(by_id) == 576
        and len(texts) == len(indexed) == 2304,
        "Missing or duplicated prompt",
    )
    rows = []
    for form, shared, i in product(FORMS, (False, True), range(48, 96)):
        p = original[i]
        pid = f"pictured-dev-93-recipient-{i:03d}"
        wid = f"{pid}-{form}-{int(shared)}"
        require(
            pid == p["world_id"] and wid in by_id and links.get(wid) == donors[pid],
            "Invalid layout or link",
        )
        w = by_id[wid]
        codes, order = options(p, form, i)
        require(
            w["parent"] == pid
            and w["form"] == form
            and w["codes"] == codes
            and w["choice_order"] == order,
            "Invalid form or code order",
        )
        for field in (
            "seed",
            "side",
            "split",
            "objects",
            "agents",
            "initial",
            "locations",
            "mention_order",
        ):
            require(w[field] == p[field], f"Changed {field}")
        (move,) = p["variants"]["0"]["events"]
        initial = p["initial"]
        origin = initial[move["object"]]
        other = initial[1 - move["object"]]
        (spare,) = set(range(3)) - set(initial)
        dest = other if shared else spare
        mapping = dict(zip(codes, order, strict=True))
        for visible, q in product((False, True), QUERIES):
            old = archived[pid, visible, q]
            r = indexed[wid, visible, q]
            variant = w["variants"][str(int(visible))]
            require(
                variant["events"]
                == [{**move, "destination": dest, "visible": visible}],
                "Changed move",
            )
            expected = other if q == "unrelated" else (dest if visible else origin)
            require(
                r["codes"] == codes
                and r["code_to_index"] == mapping
                and mapping[r["gold"]] == expected == variant["answers"][q],
                "Wrong codebook or gold",
            )
            text = reconstruct(old, form, spare, dest, codes, order)
            require(
                r["render_id"] == f"{wid}-{lang}-{q}-{int(visible)}"
                and r["language"] == old["language"] == lang
                and r["text"] == text
                and r["prompt_checksum"] == sha(text.encode()),
                "Prompt mismatch",
            )
            rows.append((r, origin))
    return rows


def signed_coordinates(rows, vector):
    """Same signed shift and starting coordinates for both questions."""
    signs = np.array([-1 if r["visible"] else 1 for r in rows])
    for field in ("before", "shift"):
        x = np.asarray([r[field] for r in rows], dtype=float)
        require(
            x.shape == (len(rows), 4)
            and np.isfinite(x).all()
            and np.array_equal(x[::2], x[1::2]),
            "Invalid or question-dependent projection",
        )
        if field == "shift":
            np.testing.assert_allclose(x, signs[:, None] * vector, rtol=1e-4, atol=2e-4)


def score_rows(records, panel, vector=None):
    raw = {key(r): r for r in records}
    require(len(records) == len(panel) == len(raw), "Duplicate or missing prediction")
    ordered = []
    values = []
    for p, origin in panel:
        row = raw[key(p)]
        require(
            all(p[f] == row[f] for f in ("render_id", "gold", "codes")),
            "Mismatched metadata",
        )
        pred, margin, tie = choice(row)
        values.append(
            (
                p["code_to_index"][pred],
                margin > 0,
                tie,
                origin,
                p["code_to_index"][p["gold"]],
            )
        )
        ordered.append(row)
    if vector is not None:
        signed_coordinates(ordered, vector)
    return tuple(
        np.asarray(field).reshape(SHAPE) for field in zip(*values, strict=True)
    )


def summarize(clean, edited):
    pred, strict, ties, origin, truth = clean
    after, hit, postties, _, _ = edited
    obs = 0
    ctrl = 1
    counterfactual = (after[..., obs] == truth[:, :, :, ::-1, obs]) & ~postties[
        ..., obs
    ]
    stationary = pred[..., ctrl]
    post = after[..., ctrl]
    changed = post != stationary
    same_transition = (stationary == stationary[0]) & (post == post[0])
    before_ok, after_ok = strict[..., ctrl], hit[..., ctrl]
    return {
        "clean_obs_both": strict[..., obs].all(-1).sum(-1),
        "clean_obs": strict[..., obs].sum((-2, -1)),
        "clean_ctrl_both": before_ok.all(-1).sum(-1),
        "clean_ctrl": before_ok.sum((-2, -1)),
        "edited_ctrl": after_ok.sum((-2, -1)),
        "ctrl_changed": changed.sum((-2, -1)),
        "lost": (before_ok & ~after_ok).sum((-2, -1)),
        "repaired": (~before_ok & after_ok).sum((-2, -1)),
        "changed_to_origin": (changed & (post == origin[..., ctrl])).sum((-2, -1)),
        "natural_pairs": (stationary[..., 0] != stationary[..., 1]).sum(-1),
        "strict_target": counterfactual.sum((-2, -1)),
        "strict_target_both": counterfactual.all(-1).sum(-1),
        "target_stable_ctrl": (counterfactual & ~changed).sum((-2, -1)),
        "clean_ctrl_ties": ties[..., ctrl].sum((-2, -1)),
        "edited_ctrl_ties": postties[..., ctrl].sum((-2, -1)),
        "edited_obs_ties": postties[..., obs].sum((-2, -1)),
        "also_changed_base": (changed & changed[0]).sum((-2, -1)),
        "same_change_base": (changed & same_transition).sum((-2, -1)),
    }


def audit(run, parent):
    status = read(run / "status.json")
    manifest = read(run / "manifest.json")
    lang = manifest["target"]
    require(
        status["complete"] and status["manifest"] == digest(manifest), "Incomplete run"
    )
    require(
        lang in AXES
        and manifest["forms"] == list(FORMS)
        and manifest["arms"] == ["clean", "fixed"]
        and manifest["layer"] == 20
        and manifest["batch"] == 32,
        "Unexpected design",
    )
    for f in ("panel.json", "clean.json", "fixed.json"):
        require(sha((run / f).read_bytes()) == status["hashes"][f], "Hash mismatch")
    axes_file = parent / f"{lang}-axes.pt"
    archive = read(parent / "manifest.json")
    require(
        sha((parent / "manifest.json").read_bytes()) == PARENT
        and archive["config"] == manifest["config"]
        and sha(axes_file.read_bytes()) == AXES[lang] == manifest["axes"],
        "Wrong parent or axes",
    )
    axes = torch.load(axes_file, weights_only=True, map_location="cpu")
    require(
        axes["recipient"] == lang and set(axes["sources"]) == set(AXES) - {lang},
        "Wrong recipient",
    )
    panel = read(run / "panel.json")
    old = read(parent / f"recipient-{lang}-panel.json")
    require(
        digest(panel) == manifest["panels"]
        and digest(old) == archive["panels"][f"recipient-{lang}"],
        "Altered panel",
    )
    prompts = check_panel(panel, old, lang)
    clean = score_rows(read(run / "clean.json"), prompts)
    fixed = score_rows(read(run / "fixed.json"), prompts, axes["fixed"].numpy())
    summary = summarize(clean, fixed)
    print(
        f"Verified {lang} 4608 predictions. Each row has 48 observer pairs and 96 attempts."
    )
    print("form shared", *summary)
    for (j, form), h in product(enumerate(FORMS), range(2)):
        print(form, h, *(m[j, h] for m in summary.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--parent", type=Path, default=Path("runs/qwen-holdout-a100-v1")
    )
    args = parser.parse_args()
    audit(args.run, args.parent)
