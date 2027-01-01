"""Exploratory one-witness Apertus series with matched, disjoint donors."""

import argparse
import hashlib
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from experiments import (
    apertus,
    apertus_clause,
    part2,
    proposal,
    stage_early,
    stage_grid,
)
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score

LANGS = ("en", "fr")
BLOCK = 7
CASTS = {
    "select": "Gabriel Nina Alice Louis",
    "check": "Thomas Laura Max Sarah",
    "select_donor": "Nathan Flora Oscar Ines",
    "check_donor": "Martin Nora Colin Olivia",
    "map": "Robert Eric Denis Julia",
}
COLORS = {
    "en": ((" red", " white"), (" black", " yellow"), (" blue", " green")),
    "fr": ((" rouge", " blanche"), (" noire", " jaune"), (" bleue", " verte")),
}
OBJECTS = {
    "en": ("the stamp", "the book", "the pen", "the ball"),
    "fr": ("le timbre", "le livre", "le stylo", "le ballon"),
}
QUERIES = ("observer", "mover", "physical", "original_mover")


def panel(language, split):
    donor = split.endswith("_donor")
    names = CASTS[split].split()
    codes = list(COLORS[language][2 if donor else int(split == "check")])
    ids = np.random.default_rng(31).permutation(96)
    for i, ((left, right), obj, m, dst) in enumerate(
        product(combinations(names, 2), range(4), range(2), range(2))
    ):
        x, y = (left, right) if (i // 4 + i // 16) % 2 else (right, left)
        a, b = (left, right) if m else (right, left)
        item = (OBJECTS if donor else proposal.OBJECTS)[language][obj]
        old, new = codes[1 - dst], codes[dst]
        for seen in [False, True]:
            cue = proposal.CUES[language][0][int(seen)]
            if language == "en":
                story = f"{x} and {y} both know that {item} is in the{old} box. {b} moves {item} to the{new} box. {a} {cue} this move."
                stem = f" thinks {item} is in the"
                prompts = [
                    f" {a}" + stem,
                    f" {b}, who moved {item}," + stem,
                    f" {item.capitalize()} is now in the",
                    f" {b}" + stem,
                ]
            else:
                story = f"{x} et {y} savent que {item} est dans la boîte{old}. {b} déplace {item} dans la boîte{new}. {a} {cue} ce déplacement."
                stem = f" pense que {item} est dans la boîte"
                prompts = [
                    f" {a}" + stem,
                    f" {b}, qui a déplacé {item}," + stem,
                    f" {item.capitalize()} est maintenant dans la boîte",
                    f" {b}" + stem,
                ]
            for j, query in enumerate(
                QUERIES[:1] if donor or split == "map" else QUERIES
            ):
                text = story + prompts[j]
                wid = f"simple-{split}-{i:03d}"
                yield {
                    "world_id": wid,
                    "split": split,
                    "language": language,
                    "visible": seen,
                    "idx": int(ids[i]),
                    "physical": dst,
                    "story": story,
                    "text": text,
                    "query": query,
                    "codes": codes,
                    "gold": codes[1 - dst if not seen and j == 0 else dst],
                    "render_id": f"{wid}-{language}-{int(seen)}-{query}",
                    "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
                }


def prepare(tok, language):
    panels = {k: list(panel(language, k)) for k in CASTS}
    for rows in panels.values():
        proposal.encode(tok, rows)
        for r in rows:
            prefix = tok(r["story"]).input_ids
            cue = proposal.CUES[language][0][int(r["visible"])]
            end = (
                " " + cue + (" this move." if language == "en" else " ce déplacement.")
            )
            tail = tok(end, add_special_tokens=False).input_ids
            if (
                len(tail) < 4
                or prefix[-len(tail) :] != tail
                or prefix != r["ids"][: len(prefix)]
            ):
                raise ValueError("Unmatched prefix or suffix")
            r["position"] = len(prefix) - len(r["ids"]) - 1
    panels["fit"] = apertus_clause.prepare(tok, language)[0]
    return panels


def project(h, axis):
    return (h.float() * axis).sum(-1)


def rotate(x, y, d):
    """Orthogonal Procrustes in four scalar coordinates, on independent histories."""
    a, b = x.mean(0), y.mean(0)
    u, _, vh = torch.linalg.svd((x - a).T @ (y - b))
    return (d - a) @ (u @ vh) + b


def apply_edit(h, axis, values, arm):
    before = project(h, axis)
    delta = values - before
    direction = axis
    if arm == "random":
        r = torch.randn(axis.shape, generator=torch.Generator().manual_seed(30)).to(
            axis.device
        )
        direction = F.normalize(r - project(r, axis)[:, None] * axis, dim=-1)
    if arm == "reverse":
        delta = -delta
    return (h.float() + delta[:, :, None] * direction).to(h.dtype)


def forward(net, tok, rows, axis, donors, arm):
    records = []
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        idx = apertus_clause.indices(batch, net.device)
        keys = [2 * r["idx"] + int(r["visible"] == (arm == "same")) for r in batch]
        values = donors[keys]
        metrics = []

        def hook(module, args, out, idx=idx, values=values, metrics=metrics):
            h = out[0] if isinstance(out, tuple) else out
            orig = h[idx]
            if arm != "clean":
                h[idx] = apply_edit(orig, axis, values, arm)
            metrics.extend(
                torch.cat(
                    [
                        project(orig, axis),
                        values,
                        project(h[idx], axis),
                        (h[idx].float() - orig.float())
                        .flatten(1)
                        .norm(dim=1, keepdim=True),
                    ],
                    1,
                ).tolist()
            )

        with net.model.layers[BLOCK].register_forward_hook(hook):
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        for r, s, p in zip(batch, score(batch, logits), metrics, strict=True):
            records.append(
                {
                    **{
                        k: r[k]
                        for k in (
                            "world_id",
                            "render_id",
                            "idx",
                            "visible",
                            "query",
                            "gold",
                            "physical",
                            "prompt_checksum",
                        )
                    },
                    **s,
                    "top_correct": s["top"]
                    == r["code_ids"][r["codes"].index(r["gold"])],
                    "before": p[:4],
                    "requested": p[4:8],
                    "after": p[8:12],
                    "norm": p[12],
                }
            )
    return pd.DataFrame(records)


def wide(frame, col):
    return frame.pivot(
        index=["world_id", "visible"], columns="query", values=col
    ).sort_index()


def assess(base, frame, valid):
    if not base.render_id.equals(frame.render_id) or not base.gold.equals(frame.gold):
        raise ValueError("Unaligned")
    margin = wide(base, "margin")
    clean = margin.observer.gt(0)
    both = clean.groupby(level=0).transform("all")
    stable = wide(base, "pred") == wide(frame, "pred")
    after = wide(frame, "margin").observer
    eligible = clean & valid[wide(base, "idx").observer.to_numpy()]
    seen = eligible.index.get_level_values("visible")
    win = after.lt(0)
    hits = eligible & win
    joint = hits & stable.mover & stable.physical
    n = len(win)
    row = dict(
        n=n,
        observer=int(clean.sum()),
        physical_correct=int(margin.physical.gt(0).sum()),
        mover_correct=int(margin.mover.gt(0).sum()),
        paired=int(both.sum() // 2),
        pairs=n // 2,
        eligible=int(eligible.sum()),
        wins=int(hits.sum()),
        ties=int((eligible & after.eq(0)).sum()),
        all_hits=int(win.sum()),
        switches=int((win & clean).sum()),
        paired_hits=int((both & win).sum()),
        joint=int(joint.sum()),
        add=int((hits & ~seen).sum()),
        remove=int((hits & seen).sum()),
        add_n=int((eligible & ~seen).sum()),
        remove_n=int((eligible & seen).sum()),
        margin_shift=(margin.observer - after)[eligible].mean(),
        outside=frame[frame["query"] == "observer"].outside.mean(),
        top_correct=int(wide(frame, "top_correct").observer.sum()),
        norm=frame.norm.mean(),
        **{q + "_stable": int(stable[q].sum()) for q in QUERIES},
    )
    row["competent"] = (
        min(row["observer"], row["physical_correct"]) >= 0.8 * n
        and row["paired"] >= 0.75 * row["pairs"]
    )
    return row, np.stack(
        [eligible, hits, stable.mover, stable.physical, stable.observer], 1
    ).reshape(n // 2, 2, 5).sum(1)


def intervals(trials, reference=None):
    """Paired bootstrap of entire recipient plus translated donor clusters."""
    e = trials["swap"]
    if not e[:, 0].sum():
        return {}
    draws = np.random.default_rng(31).multinomial(
        len(e), np.full(len(e), 1 / len(e)), size=5000
    )
    n = draws @ e[:, 0]

    def rate(x):
        return (draws @ x) / np.maximum(n, 1)

    wins = rate(e[:, 1])
    out = {"iia_low": np.quantile(wins, 0.025), "iia_high": np.quantile(wins, 0.975)}
    if "random" in trials:
        sham = np.maximum(rate(trials["random"][:, 1]), rate(trials["reverse"][:, 1]))
        out.update(sham_lower=np.quantile(wins - sham, 0.025))
    if reference is not None:
        if not np.array_equal(e[:, 0], reference[:, 0]):
            raise ValueError("Different transfer masks")
        gap = rate(reference[:, 1] - e[:, 1])
        out.update(
            gap=(reference[:, 1] - e[:, 1]).sum() / e[:, 0].sum(),
            gap_lower=np.quantile(gap, 0.05),
            gap_upper=np.quantile(gap, 0.95),
        )
    return out


def passes(rows):
    x = rows["swap"]
    return bool(
        x["competent"]
        and min(x["add"], x["remove"]) > 0
        and x["wins"] >= 0.7 * x["eligible"]
        and min(
            x["mover_stable"], x["physical_stable"], rows["same"]["observer_stable"]
        )
        >= 0.9 * x["n"]
        and x["wins"] - max(rows[a]["wins"] for a in ("random", "reverse"))
        >= 0.3 * x["eligible"]
        and x.get("sham_lower", 0) > 0
    )


def snapshot(age, verify):
    mod = {"15000": apertus, "210": stage_early}.get(age, stage_grid)
    arg = (age,) if mod == stage_grid else ()
    rev = stage_grid.REVISIONS[age] if arg else mod.REV
    if verify:
        mod.verify_snapshot(*arg)
    return mod.DEST, rev, mod.tokenizer(*arg)


def save_frame(frame, path):
    frame.to_parquet(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)


def capture(net, tok, rows):
    x, s = apertus_clause.capture(net, tok, rows)
    return x[:, part2.LAYERS.index(BLOCK)].contiguous(), s


def readouts(features, fit, split, age):
    """Read an observation from the same four sites using a frozen source classifier."""
    results = []
    for src in LANGS:
        x = fit[src].flatten(1)
        center = x.mean(0)
        x = x - center
        rms = x.square().sum(1).mean().sqrt()
        x = x / rms
        labels = torch.arange(len(x), device=x.device) % 2
        w = x.T @ torch.linalg.solve(
            x @ x.T + 0.1 * torch.eye(len(x), device=x.device), labels.float() * 2 - 1
        )
        for tgt, h in features.items():
            raw = ((h.flatten(1) - center) / rms) @ w
            ok = (raw > 0) == labels
            results.append(
                {
                    "age": age,
                    "split": split,
                    "source": src,
                    "target": tgt,
                    "n": len(ok),
                    "correct": int(ok.sum()),
                    "pairs": len(ok) // 2,
                    "both": int(ok.reshape(-1, 2).all(1).sum()),
                }
            )
    return results


def run(net, tok, panels, age, out):
    fit = {s: capture(net, tok, panels[s]["fit"])[0] for s in LANGS}
    axes = {s: F.normalize((h[1::2] - h[::2]).mean(0), dim=-1) for s, h in fit.items()}
    mapping = {
        s: project(capture(net, tok, panels[s]["map"])[0], axes[s]) for s in LANGS
    }
    cache.atomic(
        out / "coordinates.pt",
        {
            "axes": {s: a.cpu() for s, a in axes.items()},
            "map": {s: a.cpu() for s, a in mapping.items()},
        },
    )
    results = []
    probes = []
    screen = {}
    for split in ("select", "check"):
        donors = {}
        valid = np.ones(96, dtype=bool)
        features = {}
        for s in LANGS:
            rows = panels[s][split + "_donor"]
            donors[s], scores = capture(net, tok, rows)
            valid &= np.array([r["margin"] > 0 for r in scores]).reshape(-1, 2).all(1)
            save_frame(
                pd.DataFrame([{**r, **v} for r, v in zip(rows, scores, strict=True)]),
                out / f"{split}-{s}-donors.parquet",
            )
            features[s] = capture(
                net, tok, [r for r in panels[s][split] if r["query"] == "observer"]
            )[0]
        cache.atomic(
            out / f"{split}-donors.pt",
            {
                s: {k: project(h, a).cpu() for k, a in axes.items()}
                for s, h in donors.items()
            },
        )
        probes.extend(readouts(features, fit, split, age))
        cache.atomic(out / "readouts.csv", pd.DataFrame(probes).to_csv(index=False))
        base = {}
        local = {}
        for target in LANGS:
            rows = panels[target][split]
            for basis in ["local", "native"] if target == "fr" else ["local"]:
                axis = axes["en" if basis == "native" else target]
                values = project(donors[target], axis)
                summaries = {}
                trials = {}
                for arm in (["clean"] if basis == "local" else []) + [
                    "swap",
                    "same",
                    "random",
                    "reverse",
                ]:
                    frame = forward(net, tok, rows, axis, values, arm)
                    if arm == "clean":
                        base[target] = frame
                    report, t = assess(base[target], frame, valid)
                    report.update(
                        split=split,
                        age=age,
                        source=target,
                        target=target,
                        basis=basis,
                        arm=arm,
                        donors=int(valid.sum()),
                    )
                    results.append(report)
                    save_frame(frame, out / f"{split}-{target}-{basis}-{arm}.parquet")
                    summaries[arm] = report
                    trials[arm] = t
                    if not report["competent"]:
                        break
                if "swap" in summaries:
                    r = summaries["swap"]
                    r.update(intervals(trials))
                    r["pass_screen"] = passes(summaries)
                    local[target, basis] = (r["pass_screen"], trials["swap"])
                    print(
                        split,
                        target,
                        basis,
                        r["wins"],
                        r["eligible"],
                        r["mover_stable"],
                        r["original_mover_stable"],
                        r["pass_screen"],
                        flush=True,
                    )
                else:
                    print(
                        split,
                        target,
                        basis,
                        "unqualified",
                        report["paired"],
                        flush=True,
                    )
                    break
                cache.atomic(
                    out / "qualification.csv", pd.DataFrame(results).to_csv(index=False)
                )
        for mode in ("native", "mapped"):
            bases = {"en": "local", "fr": "native" if mode == "native" else "local"}
            qualified = all(local.get((t, b), (False,))[0] for t, b in bases.items())
            if split == "select":
                screen[mode] = qualified
            if not (qualified and screen[mode]):
                continue
            for src, tgt in [LANGS, LANGS[::-1]]:
                axis = axes[tgt if mode == "mapped" else "en"]
                values = project(donors[src], axis)
                if mode == "mapped":
                    values = rotate(
                        mapping[src], mapping[tgt], project(donors[src], axes[src])
                    )
                trials = {}
                summaries = {}
                for arm in ("swap", "same", "random", "reverse"):
                    frame = forward(net, tok, panels[tgt][split], axis, values, arm)
                    r, t = assess(base[tgt], frame, valid)
                    r.update(
                        split=split,
                        age=age,
                        source=src,
                        target=tgt,
                        basis=mode,
                        arm=arm,
                        donors=int(valid.sum()),
                    )
                    results.append(r)
                    save_frame(frame, out / f"{split}-{src}-{tgt}-{mode}-{arm}.parquet")
                    summaries[arm] = r
                    trials[arm] = t
                r = summaries["swap"]
                r.update(intervals(trials, local[tgt, bases[tgt]][1]))
                r["pass_screen"] = passes(summaries) and r["gap_upper"] <= 0.10
                print(
                    split,
                    src,
                    tgt,
                    mode,
                    r["wins"],
                    r["eligible"],
                    r["gap_upper"],
                    r["pass_screen"],
                    flush=True,
                )
        cache.atomic(
            out / "qualification.csv", pd.DataFrame(results).to_csv(index=False)
        )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--age", choices=["15000", "210", *stage_grid.REVISIONS], required=True
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    path, rev, tok = snapshot(args.age, not args.validate)
    panels = {s: prepare(tok, s) for s in LANGS}
    manifest = {
        "age": args.age,
        "revision": rev,
        "block": BLOCK,
        "seed": 31,
        "panel_hash": digest(panels),
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(apertus_clause.__file__),
                Path(proposal.__file__),
            )
        },
    }
    print(manifest, flush=True)
    if args.validate:
        return
    check_run(args.out, manifest, False)
    preflight(args.out)
    cache.save(args.out / "panels.json", panels)
    start = perf_counter()
    net = (
        AutoModelForCausalLM.from_pretrained(
            path,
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
    run(net, tok, panels, args.age, args.out)
    cache.save(
        args.out / "status.json",
        {
            "manifest": digest(manifest),
            "complete": True,
            "passed": None,
            "purpose": "exploratory one-witness screen",
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )


if __name__ == "__main__":
    main()
