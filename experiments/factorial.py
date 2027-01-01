"""Exploratory block-20 composition with a same-world destination positive control."""

import json
import random
from collections import defaultdict
from itertools import product
from pathlib import Path

import torch
import yaml

from shared_computation import model
from shared_computation.cache import capture, save
from shared_computation.clause import development_panel
from shared_computation.cli import check_run, digest
from shared_computation.patch import random_shift
from shared_computation.pilot import clock, profile
from shared_computation.render import render
from shared_computation.score import score
from shared_computation.selective import LAYER, QUERIES, Assay, project
from shared_computation.world import answers, replay

if __package__:
    from .calibration import fingerprint, load_basis
else:
    from calibration import fingerprint, load_basis

ARMS = ("zero", "visibility", "destination", "joint", "random")


def alternate(w):
    variants = {}
    for value, variant in w["variants"].items():
        (e,) = variant["events"]
        dst = 3 - w["initial"][e["object"]] - e["destination"]
        events = [{**e, "destination": dst}]
        states = replay(w["initial"], events)
        variants[value] = {
            "events": events,
            "states": states,
            "answers": answers(states, events),
        }
    return {**w, "variants": variants}


def select(worlds, tok, languages, seed):
    """Fixed lexical eligibility before inference. Balance roles and co-location."""
    pool = defaultdict(list)
    for w in worlds:
        (e,) = w["variants"]["0"]["events"]
        other = alternate(w)

        def length(world, lang):
            text = render(world, lang, "explicit", "observer", False)["text"]
            return len(tok(text, add_special_tokens=False)["input_ids"])

        if all(length(w, l) == length(other, l) for l in languages):
            together = e["destination"] == w["initial"][1 - e["object"]]
            pool[e["mover"], e["object"], together].append(other)
    roles = list(product(range(2), repeat=2))
    feasible = [
        ns
        for ns in product(range(7), repeat=4)
        if sum(ns) == 12
        and all(
            n <= len(pool[m, o, True]) and 6 - n <= len(pool[m, o, False])
            for (m, o), n in zip(roles, ns, strict=True)
        )
    ]
    if not feasible:
        raise ValueError("No balanced set of equal-width destination edits")
    counts = min(feasible, key=lambda ns: sum((n - 3) ** 2 for n in ns))
    rng = random.Random(f"factorial/{seed}")
    return [
        w
        for (m, o), n in zip(roles, counts, strict=True)
        for together in (True, False)
        for w in rng.sample(pool[m, o, together], n if together else 6 - n)
    ]


def _span(a, b):
    """Count from first changed token through event punctuation, inclusive."""
    end = a["positions"]["event_end"]
    diffs = [
        i for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True)) if x != y
    ]
    if (
        not diffs
        or end != b["positions"]["event_end"]
        or not a["positions"]["object"]
        < diffs[0]
        <= diffs[-1]
        <= a["positions"]["destination"]
        < end
        or end >= a["positions"]["query.item"]
        or a["code_to_index"] != b["code_to_index"]
    ):
        raise ValueError("Misaligned destination")
    return end - diffs[0] + 1


def prepare_sites(base, alt):
    widths = {}
    for k in alt.keys:
        w, v, _ = k
        width = _span(base.data[k], alt.data[k])
        if widths.setdefault((w, v), width) != width:
            raise ValueError("Query-dependent width")
        for task in (base, alt):
            r = task.data[k]
            end = r["positions"]["event_end"]
            if r["ids"][: end + 1] != task.data[w, v, "observer"]["ids"][: end + 1]:
                raise ValueError("Query-dependent prefix")
    n = max(widths.values())
    # Anchor each span at its own event end. Zero-pad shorter edits on the left.
    sites = [f"suffix_{i}" for i in range(n)]
    for k in alt.keys:
        for task in (base, alt):
            p = task.data[k]["positions"]
            p.update({site: p["event_end"] - n + 1 + j for j, site in enumerate(sites)})
            if p[sites[-len(task.sites)]] != p["visibility"]:
                raise ValueError("Visibility span mismatch")
    base.sites = sites
    return widths


def shifts(base, alt, keys, widths, basis, scale, seed):
    first = keys[:: len(QUERIES)]
    if keys != [(w, v, q) for w, v, _ in first for q in QUERIES]:
        raise ValueError("Queries must stay together")
    rows = [task.data[k] for task in (base, alt) for k in first]
    with capture(base.net, rows, [LAYER], base.sites) as features:
        base.net(**model.inputs(rows, base.tok, base.net.device), logits_to_keep=1)
    original, changed = features[0].float().chunk(2)
    d = changed - original
    for i, (w, v, _) in enumerate(first):
        d[i, : -widths[w, v]] = 0
    vshift = torch.zeros_like(d)
    vshift[:, -len(basis) :] = scale * project(base.delta(first), basis)
    joint = d + vshift
    noise = random_shift(joint, torch.Generator(device=d.device).manual_seed(seed))
    edits = {
        "zero": torch.zeros_like(d),
        "visibility": vshift,
        "destination": d,
        "joint": joint,
        "random": noise,
    }
    return {arm: x.repeat_interleave(len(QUERIES), dim=0) for arm, x in edits.items()}


def label(base, alt, key):
    w, v, q = key
    donor = base.matches[w]
    r = base.data[key]
    scores = {
        "zero": (base, key),
        "visibility": (base, (w, not v, q)),
        "destination": (alt, key),
        "joint": (alt, (w, not v, q)),
    }
    gold = {arm: t.data[k]["gold"] for arm, (t, k) in scores.items()}
    text = {arm: t.clean[k]["pred"] for arm, (t, k) in scores.items()}
    if set(r["codes"]) & set(base.data[donor, v, "observer"]["codes"]):
        raise ValueError("Overlapping donor labels")
    expected = {
        "observer": (True, v, True),
        "unrelated": (False, False, False),
        "physical": (False, True, True),
        "mover": (False, True, True),
    }[q]
    if tuple(gold[a] != gold["zero"] for a in ARMS[1:4]) != expected:
        raise ValueError("Invalid intervention labels")
    return {
        "world_id": w,
        "visible": v,
        "query": q,
        "donor": donor,
        "language": r["language"],
        "render_id": r["render_id"],
        "prompt_checksum": r["prompt_checksum"],
        "codes": r["codes"],
        "oracle": gold,
        "natural": text,
        "donor_ok": all(
            base.clean[donor, b, "observer"]["correct"] for b in (True, False)
        ),
    }


def summarize(rows):
    if len({r["render_id"] for r in rows}) != len(rows) or not rows:
        raise ValueError("Missing or repeated rows")
    groups = defaultdict(list)
    for r in rows:
        groups[r["world_id"], r["visible"]].append(r)
    if any(
        {r["query"] for r in g} != set(QUERIES)
        or len(g) != 4
        or (w, not v) not in groups
        for (w, v), g in groups.items()
    ):
        raise ValueError("Incomplete factorial groups")

    def pred(r, a):
        return r["outcomes"][a]["pred"]

    def hit(r, a, ref):
        return pred(r, a) == r["oracle"][ref]

    if any(pred(r, "zero") != r["natural"]["zero"] for r in rows):
        raise ValueError("Zero edit changed prediction")
    result = {}
    for arm in ARMS[1:4]:
        by_query = {}
        for q, v in product(QUERIES, (False, True)):
            g = [r for r in rows if r["query"] == q and r["visible"] == v]
            changed = {r["oracle"][arm] != r["oracle"]["zero"] for r in g}
            if len(changed) != 1:
                raise ValueError("Inconsistent oracle")
            ok = [
                r
                for r in g
                if hit(r, "zero", "zero")
                and (arm == "destination" or r["donor_ok"])
                and (
                    arm == "visibility"
                    or r["natural"]["destination"] == r["oracle"]["destination"]
                )
            ]
            by_query[f"{q}_{int(v)}"] = {
                "changed": changed.pop(),
                "n": len(g),
                "eligible": len(ok),
                "hits": sum(hit(r, arm, arm) for r in g),
                "eligible_hits": sum(hit(r, arm, arm) for r in ok),
                "text_hits": sum(r["natural"][arm] == r["oracle"][arm] for r in g),
                "flips": sum(pred(r, arm) != pred(r, "zero") for r in g),
                "preserved": sum(pred(r, arm) == pred(r, "zero") for r in g),
                "zero_hits": sum(hit(r, "zero", arm) for r in g),
                "joint_random_hits": sum(hit(r, "random", arm) for r in g),
            }
        result[arm] = by_query
    # Compare adding D with and without V on the same recipient. The observer
    # must change only on the visible branch. Physical and mover change on both.
    interaction = {}
    for q in QUERIES:
        g = [r for r in rows if r["query"] == q]

        def responds(r, seen):
            a, b = (
                ("zero", "destination")
                if r["visible"] == seen
                else ("visibility", "joint")
            )
            return pred(r, a) != pred(r, b)

        interaction[q] = {
            "n": len(g),
            "seen_flips": sum(responds(r, True) for r in g),
            "missed_flips": sum(responds(r, False) for r in g),
            "seen_only": sum(responds(r, True) and not responds(r, False) for r in g),
            "all_four_correct": sum(all(hit(r, a, a) for a in ARMS[:4]) for r in g),
            "text_all_four_correct": sum(r["oracle"] == r["natural"] for r in g),
        }
    result["interaction"] = interaction
    result["edits"] = len(groups)
    result["joint_selective"] = sum(
        all(
            hit(r, "joint", "joint")
            if r["query"] != "unrelated"
            else pred(r, "joint") == pred(r, "zero")
            for r in g
        )
        for g in groups.values()
    )
    result["all_four_all_queries"] = sum(
        all(hit(r, a, a) for r in g for a in ARMS[:4]) for g in groups.values()
    )
    return result


@torch.no_grad()
def run(net, tok, out, seed=30):
    root = Path("runs/calibration")
    status = json.loads((root / "status.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    langs = status.get("qualified")
    if (
        seed != 30
        or not langs
        or len(set(langs)) != len(langs)
        or cfg != manifest["config"]
        or digest(manifest) != status["manifest"]
        or net.training
    ):
        raise ValueError("Missing or incompatible calibration")
    worlds, matches, rows = development_panel(seed)
    if digest((worlds, matches, rows)) != manifest["inputs"]["panels"]["dev"]:
        raise ValueError("Calibration development worlds changed")
    bases = Path("runs/protected")
    for lang in langs:
        cal = status["results"][lang]
        if (
            lang not in cfg["languages"]
            or not cal["dev"]["passed"]
            or not cal["fresh"]["passed"]
            or fingerprint(bases / lang / "basis.pt")
            != manifest["inputs"]["bases"][lang]
        ):
            raise ValueError("Unqualified language or basis")
    changed = select(worlds, tok, langs, seed)
    recipients = {w["world_id"]: matches[w["world_id"]] for w in changed}
    # Keep the recipient batches identical during clean and zero-shift passes.
    original = (worlds, recipients | matches, rows)
    alt_rows = [
        render(w, lang, "explicit", q, v)
        for w in changed
        for lang in langs
        for v in (False, True)
        for q in QUERIES
    ]
    for r in alt_rows:
        r["render_id"] += "-alternate"
    folder = Path(out) / "factorial"
    check_run(
        folder,
        {
            "source": fingerprint(Path(__file__)),
            "calibration": digest(status),
            "panel": digest(alt_rows),
            "seed": seed,
        },
        resume=True,
    )
    results = {}
    for lang in langs:
        dest = folder / lang
        dest.mkdir(exist_ok=True)
        scale = status["results"][lang]["scale"]
        basis = load_basis(bases, lang, cfg).to(net.device)
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        base = Assay(net, tok, original, lang, QUERIES)
        alt = Assay(net, tok, (changed, recipients, alt_rows), lang, QUERIES)
        if (
            base.sites != alt.sites
            or len(base.sites) != len(basis)
            or base.keys[: len(alt.keys)] != alt.keys
        ):
            raise ValueError("Incompatible site or recipient order")
        widths = prepare_sites(base, alt)
        save(dest / "prompts.json", [t.data[k] for k in alt.keys for t in (base, alt)])
        total = sum(r["tokens"] for t in (base, alt) for r in t.data.values())
        records = []
        for i in range(0, len(alt.keys), 32):
            keys = alt.keys[i : i + 32]
            path = dest / f"batch_{i:03}.json"
            labels = [label(base, alt, k) for k in keys]
            if not path.exists():
                batch = [base.data[k] for k in keys]
                dx = shifts(base, alt, keys, widths, basis, scale, seed + i)
                total += len(ARMS) * sum(r["tokens"] for r in batch) + sum(
                    t.data[k]["tokens"] for t in (base, alt) for k in keys[::4]
                )
                shard = [{**entry, "outcomes": {}} for entry in labels]
                for arm, x in dx.items():
                    predictions = score(batch, base.forward(keys, x))
                    for r, p, norm in zip(
                        shard,
                        predictions,
                        x.flatten(1).norm(dim=1).tolist(),
                        strict=True,
                    ):
                        # score() uses the unedited label. Avoid reporting its
                        # correctness or margin as a counterfactual measure.
                        p.pop("correct")
                        p.pop("margin")
                        r["outcomes"][arm] = {**p, "patch_norm": norm}
                save(path, shard)
            saved = json.loads(path.read_text())
            if any(
                {k: r[k] for k in entry} != entry
                for r, entry in zip(saved, labels, strict=True)
            ):
                raise ValueError("Mismatched shard")
            records.extend(saved)
        results[lang] = {
            **summarize(records),
            "scale": scale,
            "profile": profile(start, total),
        }
        save(folder / "summary.json", results)
        print(lang, results[lang]["interaction"], flush=True)
    return results
