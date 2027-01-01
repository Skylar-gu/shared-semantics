"""Apertus 15T English two-witness assignment transfer, both clauses at block 7."""

import argparse
import hashlib
from itertools import batched, product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from experiments import apertus, proposal
from experiments import role_panel as rp
from experiments import role_viewpoint as view
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score

BLOCK = 7
QUESTIONS = ("A", "B", "physical", "mover")
ARMS = ("clean", "swap", "same", "random", "self_full")
BATCH = 32
SITES = tuple(f"site{i}" for i in range(10))
VOCAB = {
    "basis": (
        "Robert Eric Denis Julia",
        ("the cup", "the pencil", "the toy", "the spoon"),
        (" black", " yellow"),
    ),
    "donor": (
        "Louise Marc Elise Louis",
        ("the stamp", "the book", "the pen", "the ball"),
        (" blue", " green"),
    ),
    "dev": (
        " ".join(rp.NAMES["en"].split()[4:]),
        tuple(proposal.OBJECTS["en"]),
        tuple(proposal.COLORS["en"]),
    ),
}


def panel(kind):
    names, objects, colors = VOCAB[kind]
    rows = []
    split = "dev" if kind == "dev" else "fit"
    cast = rp.NAMES["en"] if split == "dev" else names
    with (
        patch.dict(rp.NAMES, {"en": cast}),
        patch.dict(proposal.OBJECTS, {"en": list(objects)}),
        patch.dict(proposal.COLORS, {"en": list(colors)}),
    ):
        for w in rp.worlds(split):
            if kind != "dev":
                w["world_id"] = w["world_id"].replace("panel-fit", f"donor-{kind}-fit")
            # Identify the first nonmover in the opening, independently of queried role.
            a, _, m = w["roles"]
            first = next(x for x in w["opening"] if x != m)
            role = "A" if first == a else "B"
            for order, access in product(rp.ORDERS, ("01", "10")):
                for r in rp.render(w, "en", order, access):
                    if r["wording"] == "viewpoint":
                        continue
                    q = r["query"]
                    if q in ("A", "B"):
                        who = cast.split()[w["roles"]["AB".index(q)]]
                        r["wording"] = "view"
                        r["text"] = r["story"] + view.STEMS["en"][0].format(
                            name=who, item=objects[w["object"]]
                        )
                        r["prompt_checksum"] = hashlib.sha256(
                            r["text"].encode()
                        ).hexdigest()
                        r["render_id"] = f"{r['story_id']}-view-{q}"
                    # Positive-first and relative order fully specify a story.
                    pos = int(access["AB".index(order[0])])
                    r.update(
                        kind=kind,
                        positive_first=pos,
                        aligned=int(order[0] == role),
                        first_role=role,
                    )
                    rows.append(r)
    rows.sort(
        key=lambda r: (
            r["world_id"],
            r["positive_first"],
            r["aligned"],
            QUESTIONS.index(r["query"]),
        )
    )
    if len(rows) != 1536 or len({r["text"] for r in rows}) != 1536:
        raise ValueError("Repeated or incomplete histories")
    for group in batched(rows, 8):
        for r, s in zip(group[:4], group[4:], strict=True):
            if (
                r["query"] != s["query"]
                or r["order"] != s["order"][::-1]
                or r["access"] != s["access"][::-1]
                or sorted(r["story"]) != sorted(s["story"])
                or (r["gold"] != s["gold"]) != (r["query"] in ("A", "B"))
            ):
                raise ValueError("Invalid name counterfactual")
            r["cf_render_id"], s["cf_render_id"] = s["render_id"], r["render_id"]
    return rows


def assign(dev, donors):
    links = np.random.default_rng(31).permutation(96)
    for i, r in enumerate(dev):
        j = 4 * (int(links[i // 16]) * 4 + 2 * r["positive_first"] + r["aligned"])
        d, s = donors[j ^ 4], donors[j]
        if (
            d["positive_first"] != r["positive_first"]
            or d["aligned"] == r["aligned"]
            or s["aligned"] != r["aligned"]
            or d["world_id"] != s["world_id"]
            or set(r["codes"]) & set(d["codes"])
        ):
            raise ValueError("Donor assignment mismatch")
        r.update(donor=d["world_id"], swap=d["story_id"], same=s["story_id"])
    if len({r["donor"] for r in dev}) != 96:
        raise ValueError("Repeated donor history")


def encode(tok, rows):
    for batch in batched(rows, 128):
        proposal.encode(tok, batch)
    endpoints = {}
    for story in batched(rows, 4):
        r = story[0]
        if tuple(x["query"] for x in story) != QUESTIONS:
            raise ValueError("Query order changed")
        # Obtain both site groups from textual order alone, before the question.
        words = r["story"].split(". ")
        if len(words) != 4:
            raise ValueError("Unexpected clause count")
        prefix = ". ".join(words[:2]) + "."
        sites = []
        for i, clause in enumerate(words[2:]):
            name = clause.split()[0]
            seen = r["positive_first"] ^ i
            cue = proposal.CUES["en"][0][seen]
            prefix += " " + name
            name_ids = tok(prefix, add_special_tokens=True).input_ids
            sites.append(len(name_ids) - 1)
            prefix += f" {cue} this move."
            ids = tok(prefix, add_special_tokens=True).input_ids
            tail = tok(f" {cue} this move.", add_special_tokens=False).input_ids
            if (
                len(tail) < 4
                or ids[-len(tail) :] != tail
                or ids[: len(name_ids)] != name_ids
            ):
                raise ValueError("Token boundary shifted")
            sites.extend(range(len(ids) - 4, len(ids)))
        if prefix != r["story"] or len(set(sites)) != 10 or sites != sorted(sites):
            raise ValueError("Mismatched pre-question sites")
        for s in story:
            if s["ids"][: len(ids)] != ids or s["story_id"] != r["story_id"]:
                raise ValueError("Question changes the prefix")
            s["positions"] = dict(zip(SITES, sites, strict=True))
            for c, t in zip(s["codes"], s["code_ids"], strict=True):
                if tok.decode([t]) != c:
                    raise ValueError("Incorrect color token")
        endpoints[r["story_id"]] = {
            "ids": ids,
            "positions": r["positions"],
            "story_id": r["story_id"],
            "positive_first": r["positive_first"],
            "aligned": r["aligned"],
        }
    return list(endpoints.values())


def prepare(tok):
    for k in range(3):
        groups = [set(v[k].split() if k == 0 else v[k]) for v in VOCAB.values()]
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1 :]):
            raise ValueError("Payload overlap")
    panels = {k: panel(k) for k in VOCAB}
    assign(panels["dev"], panels["donor"])
    prior = {
        r["render_id"]: r
        for r in view.prompts("dev")
        if r["language"] == "en" and r["wording"] in ("view", "control")
    }
    if any(
        r["text"] != prior[r["render_id"]]["text"]
        or r["gold"] != prior[r["render_id"]]["gold"]
        for r in panels["dev"]
    ):
        raise ValueError("Viewpoint panel changed")
    prefixes = {k: encode(tok, rows) for k, rows in panels.items()}
    for r in panels["dev"]:
        if r["query"] != "A":
            continue
        for arm in ("swap", "same"):
            d = next(x for x in prefixes["donor"] if x["story_id"] == r[arm])
            for start in (1, 6):
                for site in SITES[start : start + 4]:
                    if r["ids"][r["positions"][site]] != d["ids"][d["positions"][site]]:
                        raise ValueError("Unmatched predicates")
    return panels, prefixes


def capture(net, tok, rows):
    values = []
    for batch in batched(rows, BATCH):
        with cache.capture(net, batch, [BLOCK], SITES) as h:
            net(**model.inputs(batch, tok, net.device), logits_to_keep=1)
        values.append(h[0])
    return torch.cat(values)


def basis(fit):
    if fit.shape[:2] != (384, 10):
        raise ValueError("Incomplete fit")
    dx = (fit[1::2].float() - fit[::2].float()).mean(0)
    if not torch.all(torch.isfinite(dx.norm(dim=1)) & (dx.norm(dim=1) > 1e-6)):
        raise ValueError("Degenerate direction")
    axes = torch.nn.functional.normalize(dx, dim=-1)
    rng = torch.Generator(device=axes.device).manual_seed(31)
    noise = torch.randn(dx.shape, device=dx.device, generator=rng)
    residual = noise - (axes * noise).sum(-1, keepdim=True) * axes
    return axes, torch.nn.functional.normalize(residual, dim=-1)


def project(x, axis):
    return (x.float() * axis).sum(-1)


def edit(x, z, axis, orth, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "clean":
        return x
    if arm == "self_full":
        return z.to(x.dtype)
    shift = (z - project(x, axis)).unsqueeze(-1)
    return (x.float() + shift * (orth if arm == "random" else axis)).to(x.dtype)


def forward(net, tok, rows, axis, orth, z_by_id, alt, arm):
    result = []
    layer = net.model.layers[BLOCK]
    for batch in batched(rows, BATCH):
        cols = torch.tensor(
            [model.positions(batch, s) for s in SITES], device=net.device
        ).T
        ix = torch.arange(len(batch), device=net.device)[:, None]
        if arm == "self_full":
            z = torch.stack([alt[r["story_id"]] for r in batch])
        elif arm != "clean":
            z = torch.stack(
                [z_by_id[r["same" if arm == "same" else "swap"]] for r in batch]
            )
        else:
            z = None
        trace = {}

        def hook(module, args, out, cols=cols, ix=ix, z=z, trace=trace):
            h = out[0] if isinstance(out, tuple) else out
            x = h[ix, cols]
            y = edit(x, z, axis, orth, arm)
            before = project(x, axis)
            request = (
                before
                if arm == "clean"
                else project(z, axis)
                if arm == "self_full"
                else z
            )
            trace.update(
                before=before,
                requested=request,
                after=project(y, axis),
                norm=(y.float() - x.float()).flatten(1).norm(dim=1),
            )
            if arm == "clean":
                return out
            changed = h.clone()
            changed[ix, cols] = y
            return (changed, *out[1:]) if isinstance(out, tuple) else changed

        handle = layer.register_forward_hook(hook)
        try:
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        finally:
            handle.remove()
        fields = {k: v.tolist() for k, v in trace.items()}
        for i, (r, p) in enumerate(zip(batch, score(batch, logits), strict=True)):
            result.append(
                {
                    **{
                        k: v
                        for k, v in r.items()
                        if k not in ("ids", "text", "story", "positions")
                    },
                    **p,
                    "arm": arm,
                    **{k: v[i] for k, v in fields.items()},
                }
            )
    return pd.DataFrame(result)


def metrics(donor, arms):
    def reshape(g, key):
        return g[key].to_numpy().reshape(96, 2, 2, 4)

    if set(arms) != set(ARMS):
        raise ValueError("Incomplete arms")
    clean = arms["clean"]
    for g in [donor, *arms.values()]:
        if (
            len(g) != 1536
            or g.render_id.duplicated().any()
            or not np.isfinite(g.margin).all()
            or list(g["query"]) != list(QUESTIONS) * 384
        ):
            raise ValueError("Missing or repeated question")
    valid = (
        donor[donor["query"].isin(["A", "B"])].groupby("story_id").margin.min().gt(0)
    )

    def lookup(key):
        return valid.loc[clean[key]].to_numpy().reshape(96, 2, 2, 4)[:, :, :, 0]

    donor_ok = lookup("swap") & lookup("same")
    original = reshape(clean, "margin") > 0
    eligible = donor_ok & original[:, :, :, :2].all(-1)
    paired = original[:, :, :, :2].all(2)
    if not np.array_equal(
        reshape(clean, "render_id")[:, :, ::-1], reshape(clean, "cf_render_id")
    ):
        raise ValueError("Misaligned counterfactuals")
    table = []
    joint_hits = {}
    for arm, g in arms.items():
        if not g.render_id.equals(clean.render_id):
            raise ValueError("Altered batches")
        margin = reshape(g, "margin")
        strict = margin[:, :, :, :2] < 0
        stable = reshape(g, "pred") == reshape(clean, "pred")
        both = strict.all(-1)
        protected = stable[:, :, :, 2:].all(-1)
        cb = eligible & both
        joint_hits[arm] = (cb & protected).sum((1, 2))
        summary = {
            "arm": arm,
            "histories": 96,
            "directed": 384,
            "changed_pairs_per_witness": 192,
            "donor_valid_pairs": int(donor_ok.sum() // 2),
            "eligible": int(eligible.sum()),
            "both": int(cb.sum()),
            "joint": int(joint_hits[arm].sum()),
            "all_both": int(both.sum()),
            "all_joint": int((both & protected).sum()),
            "clean_pairs_both": int(paired.all(-1).sum()),
            "paired_eligible": int((eligible & paired.all(-1)[:, :, None]).sum()),
            "paired_both": int((cb & paired.all(-1)[:, :, None]).sum()),
            "norm": g.norm.mean(),
        }
        for i, q in enumerate(QUESTIONS):
            summary[q + "_stable"] = int(stable[:, :, :, i].sum())
            summary[q + "_correct"] = int((margin[:, :, :, i] > 0).sum())
            if i >= 2:
                continue
            hits = strict[:, :, :, i]
            ok = donor_ok & original[:, :, :, i]
            seen = np.array([r[i] == "1" for r in clean.access[::4]]).reshape(96, 2, 2)
            summary.update(
                {
                    q + "_clean_pairs": int(paired[:, :, i].sum()),
                    q + "_eligible": int(ok.sum()),
                    q + "_win": int((hits & ok).sum()),
                    q + "_joint": int((hits & ok & protected).sum()),
                    q + "_all": int(hits.sum()),
                    q + "_ties": int((ok & (margin[:, :, :, i] == 0)).sum()),
                    q + "_add": int((hits & ok & ~seen).sum()),
                    q + "_add_n": int((ok & ~seen).sum()),
                    q + "_remove": int((hits & ok & seen).sum()),
                    q + "_remove_n": int((ok & seen).sum()),
                }
            )
        table.append(summary)
    draws = np.random.default_rng(31).multinomial(96, [1 / 96] * 96, 5000)
    den = draws @ eligible.sum((1, 2))
    valid_draw = den > 0
    diff = draws @ (joint_hits["swap"] - joint_hits["random"])
    limits = (
        np.quantile(diff[valid_draw] / den[valid_draw], [0.025, 0.975]).tolist()
        if valid_draw.any()
        else None
    )
    d = {r["arm"]: r for r in table}
    competent = (
        all(d["clean"][q + "_clean_pairs"] >= 144 for q in "AB")
        and min(d["clean"][q + "_correct"] for q in ("A", "B", "physical")) >= 308
    )
    donor_clean = reshape(donor, "margin") > 0
    donor_competent = bool(
        donor_clean[:, :, :, :2].all(2).sum((0, 1)).min() >= 144
        and donor_clean[:, :, :, :3].sum((0, 1, 2)).min() >= 308
    )
    row = d["swap"]
    screen = bool(
        competent
        and donor_competent
        and limits
        and limits[0] > 0
        and row["both"] >= 0.7 * row["eligible"]
        and min(row[q + "_stable"] for q in ("mover", "physical")) >= 346
        and all(
            d["same"][q + "_stable"] >= 346
            and row[q + "_win"] >= 0.7 * row[q + "_eligible"]
            and min(row[q + "_add"], row[q + "_remove"]) > 0
            for q in "AB"
        )
    )
    return pd.DataFrame(table), {
        "screen": screen,
        "clean_competent": competent,
        "donor_competent": donor_competent,
        "joint_over_random": limits,
        "valid_draws": int(valid_draw.sum()),
        "donor_pairs": donor_clean[:, :, :, :2].all(2).sum((0, 1)).tolist(),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    tok = apertus.tokenizer()
    panels, prefixes = prepare(tok)
    print("Validated", digest(panels), flush=True)
    if args.validate:
        return
    out = args.out
    manifest = {
        "block": BLOCK,
        "seed": 31,
        "batch": BATCH,
        "revision": apertus.REV,
        "snapshot": rp.verify_snapshot(apertus.DEST, apertus.REV),
        "panels": digest(panels),
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(view.__file__),
                Path(rp.__file__),
                Path(proposal.__file__),
            )
        },
    }
    check_run(out, manifest, args.resume)
    if (out / "status.json").exists():
        raise ValueError("Already complete")
    if not (out / "environment.json").exists():
        preflight(out)
    cache.save(out / "panels.json", panels)
    started = perf_counter()
    net = (
        AutoModelForCausalLM.from_pretrained(
            apertus.DEST,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )
    axis, orth = basis(capture(net, tok, prefixes["basis"]))
    donor_z = project(capture(net, tok, prefixes["donor"]), axis)
    dev_x = capture(net, tok, prefixes["dev"])
    z_by_id = {
        r["story_id"]: x for r, x in zip(prefixes["donor"], donor_z, strict=True)
    }
    alt = {r["story_id"]: dev_x[i ^ 1] for i, r in enumerate(prefixes["dev"])}
    payload = {"axis": axis.cpu(), "orth": orth.cpu(), "donors": donor_z.cpu()}
    if not (out / "coordinates.pt").exists():
        cache.atomic(out / "coordinates.pt", payload)
    else:
        torch.testing.assert_close(
            torch.load(out / "coordinates.pt", map_location="cpu", weights_only=True),
            payload,
            rtol=0,
            atol=0,
        )
    results = {}
    for name in ("donor", *ARMS):
        path = out / (name + ".parquet")
        rows = panels["donor" if name == "donor" else "dev"]
        if not path.exists():
            frame = forward(
                net,
                tok,
                rows,
                axis,
                orth,
                z_by_id,
                alt,
                "clean" if name == "donor" else name,
            )
            tmp = path.with_suffix(".tmp")
            frame.to_parquet(tmp, index=False)
            tmp.replace(path)
        results[name] = pd.read_parquet(path)
        if results[name].render_id.tolist() != [r["render_id"] for r in rows]:
            raise ValueError("Shard mismatch")
        print(name, len(results[name]), round(perf_counter() - started, 1), flush=True)
    donor = results.pop("donor")
    summary, stats = metrics(donor, results)
    cache.atomic(out / "summary.csv", summary.to_csv(index=False))
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "complete": True,
            "passed": None,
            **stats,
            "seconds": perf_counter() - started,
            "allocated": torch.cuda.max_memory_allocated(),
            "reserved": torch.cuda.max_memory_reserved(),
        },
    )
    print(stats, flush=True)


if __name__ == "__main__":
    main()
