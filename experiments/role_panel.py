"""One-object, two-witness development screen for Part 2 Experiment A.

A and B refer to fixed identities within a world. Order AB means A's access
sentence comes first. The two bits in 'access' always refer to A then B.
Name swaps preserve the sequence of affirmative and negative predicates.
The factorial contrasts hold the other person's access and sentence order
fixed. Both tasks reuse the same prompts where exactly one person sees.
"""

import argparse
import hashlib
import json
from itertools import batched, combinations, product
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from experiments import apertus, proposal
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score

SPLITS = ("fit", "dev")
_LATIN = "Louise Marc Elise Louis Annaëlle Felix Eva Martin"
NAMES = {
    "en": _LATIN,
    "fr": _LATIN,
    "zh": "小月 小青 小松 小冬 小玲 小峰 小春 小岚",
}
ORDERS = ("AB", "BA")
ACCESS = ("00", "01", "10", "11")
WORDINGS = ("belief", "viewpoint")
QUESTIONS = (*product(WORDINGS, "AB"), ("control", "physical"), ("control", "mover"))


def worlds(split):
    start = 4 * SPLITS.index(split)
    casts = list(combinations(range(start, start + 4), 3))
    for i, (g, m, obj, dst) in enumerate(
        product(range(4), range(3), range(4), range(2))
    ):
        cast = casts[g]
        # Independent rotations balance the three roles and opening positions.
        sign = 1 if (g + obj) % 2 else -1
        direction = 1 if (g // 2 + obj) % 2 else -1
        yield {
            "world_id": f"role-panel-{split}-{i:03d}",
            "split": split,
            "object": obj,
            "destination": dst,
            "roles": [cast[j % 3] for j in (m + sign, m - sign, m)],
            "opening": [cast[(2 * m + obj + direction * j) % 3] for j in range(3)],
        }


def render(w, language, order, access):
    names = NAMES[language].split()
    a, b, c = [names[i] for i in w["opening"]]
    people = dict(zip(("A", "B", "mover"), (names[i] for i in w["roles"]), strict=True))
    mover = people["mover"]
    item = proposal.OBJECTS[language][w["object"]]
    colors = proposal.COLORS[language]
    dst = w["destination"]
    old, new = (colors[k].strip() for k in (1 - dst, dst))
    if language == "en":
        head = (
            f"{a}, {b} and {c} all know that {item} is in the {old} box. "
            f"{mover} moves {item} to the {new} box."
        )
        clause = " {person} {cue} this move."
        physical = f" {item.capitalize()} is now in the"
        belief = f" {{person}} thinks {item} is in the"
        viewpoint = f" According to {{person}}, {item} is in the"
    elif language == "fr":
        head = (
            f"{a}, {b} et {c} savent que {item} est dans la boîte {old}. "
            f"{mover} déplace {item} dans la boîte {new}."
        )
        clause = " {person} {cue} ce déplacement."
        physical = f" {item.capitalize()} est maintenant dans la boîte"
        belief = f" {{person}} pense que {item} est dans la boîte"
        viewpoint = f" Selon {{person}}, {item} est dans la boîte"
    else:
        head = (
            f"{a}、{b}和{c}都知道{item}在{old}色盒子里。"
            f"{mover}把{item}移到了{new}色盒子里。"
        )
        clause = "{person}{cue}这次移动。"
        physical = f"现在装着{item}的盒子的颜色是"
        belief = f"{{person}}认为{item}在"
        viewpoint = f"在{{person}}看来，{item}在"

    seen = dict(zip("AB", map(int, access), strict=True))
    story = head + "".join(
        clause.format(person=people[q], cue=proposal.CUES[language][0][seen[q]])
        for q in order
    )
    story_id = f"{w['world_id']}-{language}-{order}-{access}"
    for wording, query in QUESTIONS:
        prompt = physical
        if query != "physical":
            form = viewpoint if wording == "viewpoint" else belief
            prompt = form.format(person=people[query])
        text = story + prompt
        yield {
            **w,
            "language": language,
            "order": order,
            "access": access,
            "story_id": story_id,
            "story": story,
            "text": text,
            "wording": wording,
            "query": query,
            "codes": colors,
            "gold": colors[dst if seen.get(query, 1) else 1 - dst],
            "render_id": f"{story_id}-{wording}-{query}",
            "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
        }


def prompts(split):
    for w, lang, order, access in product(worlds(split), NAMES, ORDERS, ACCESS):
        yield from render(w, lang, order, access)


def prepare(tok, split, *, renderer=prompts):
    rows = list(renderer(split))
    size = 96 * len(NAMES) * len(ORDERS) * len(ACCESS) * len(QUESTIONS)
    if any(len({r[k] for r in rows}) != size for k in ("render_id", "text")):
        raise ValueError("Missing or repeated role prompt")
    codes = {}
    for batch in batched(rows, 128):
        proposal.encode(tok, batch)
        stories = tok([r["story"] for r in batch], add_special_tokens=True).input_ids
        for r, prefix in zip(batch, stories, strict=True):
            if r["ids"][: len(prefix)] != prefix or prefix[0] != tok.bos_token_id:
                raise ValueError(f"Unmatched story boundary {r['render_id']}")
            r["story_tokens"] = len(prefix)
            for color, token in zip(r["codes"], r["code_ids"], strict=True):
                if (
                    tok.decode([token]) != color
                    or codes.setdefault(color, token) != token
                ):
                    raise ValueError("Unstable color token")
    return rows


def contrasts():
    """Each undirected contrast occurs once, oriented from missed to seen."""
    for q in "AB":
        for order in ORDERS:
            unseen = "01" if q == "A" else "10"
            yield "swap", q, order, unseen, order[::-1], unseen[::-1]
            for fixed in "01":
                a, b = [v for v in ACCESS if v[1 - "AB".index(q)] == fixed]
                yield "factorial", q, order, a, order, b


def compare(frame, wordings=WORDINGS):
    """Retain the two directions of each changed pair as separate columns."""
    ix = ["world_id", "language"]
    by_cell = {
        key: g.set_index(ix)
        for key, g in frame.groupby(["order", "access", "wording", "query_name"])
    }
    if len(by_cell) != 48 or any(
        len(g) != 288 or not g.index.is_unique for g in by_cell.values()
    ):
        raise ValueError("Incomplete panel")

    def endpoint(order, access, wording, q):
        other = "B" if q == "A" else "A"
        return by_cell[order, access, wording, q], {
            "other": by_cell[order, access, wording, other],
            "physical": by_cell[order, access, "control", "physical"],
            "mover": by_cell[order, access, "control", "mover"],
        }

    parts = []
    for wording, (task, q, first, before, second, after) in product(
        wordings, contrasts()
    ):
        a, left = endpoint(first, before, wording, q)
        b, right = endpoint(second, after, wording, q)
        if not (a.gold != b.gold).all():
            raise ValueError("Expected changed witness answer")
        data = pd.DataFrame(
            {
                "task": task,
                "wording": wording,
                "query": q,
                "order_missed": first,
                "order_seen": second,
                "access_missed": before,
                "access_seen": after,
                "gold_missed": a.gold,
                "gold_seen": b.gold,
                "missed_correct": a.strict,
                "seen_correct": b.strict,
                "both": a.strict & b.strict,
                "both_argmax": a.correct & b.correct,
                "both_top": a.top_correct & b.top_correct,
                "both_tied": a.tie & b.tie,
                "changed_prediction": a.pred != b.pred,
            }
        )
        for role, u in left.items():
            v = right[role]
            changed = role == "other" and task == "swap"
            if not ((u.gold != v.gold) == changed).all():
                raise ValueError("Incorrect unaffected set")
            data[f"{role}_both"] = u.strict & v.strict
            data[f"{role}_stable"] = (u.pred == v.pred) if not changed else pd.NA
        parts.append(data.reset_index())
    return pd.concat(parts, ignore_index=True)


def summarize(raw, wordings=WORDINGS):
    frame = raw.rename(columns={"query": "query_name"}).sort_values(
        ["world_id", "language"]
    )
    if (
        frame.render_id.duplicated().any()
        or len(frame) != 13824
        or not frame.margin.notna().all()
    ):
        raise ValueError("Incomplete panel")
    frame = frame.assign(strict=frame.margin > 0, tie=frame.margin == 0)
    pairs = compare(frame, wordings)
    keys = ["language", "task", "wording", "query"]
    grouped = pairs.groupby(
        keys + ["order_missed", "order_seen", "access_missed", "access_seen"]
    )
    by_pair = grouped.sum(numeric_only=True)
    by_pair["pairs"] = grouped.size()
    by_pair["other_stable"] = grouped.other_stable.sum(min_count=1)
    if len(by_pair) != 72 or not by_pair.pairs.eq(96).all():
        raise ValueError("Missing contrast")
    directional = pairs.groupby(keys + ["gold_missed", "gold_seen"]).agg(
        pairs=("both", "size"),
        both=("both", "sum"),
        missed_correct=("missed_correct", "sum"),
        seen_correct=("seen_correct", "sum"),
    )
    assignment = frame.groupby(["language", "wording", "query_name", "order", "access"])
    accuracy = assignment.agg(
        n=("strict", "size"),
        strict=("strict", "sum"),
        argmax=("correct", "sum"),
        ties=("tie", "sum"),
        outside=("outside", "mean"),
        top_correct=("top_correct", "sum"),
        top_in_colors=("top_in_colors", "sum"),
        mean_margin=("margin", "mean"),
    )
    confusion = (
        frame.groupby(
            ["language", "wording", "query_name", "order", "access", "gold", "pred"]
        )
        .size()
        .rename("n")
    )
    # Swap has four variants across both orders. Factorial has four per order.
    result = []
    for lang, task, wording in product(NAMES, ("swap", "factorial"), wordings):
        g = frame.loc[
            (frame.language == lang) & frame.wording.isin([wording, "control"])
        ]
        if task == "swap":
            g = g.loc[g.access.isin(["01", "10"])]
        p = pairs.loc[
            (pairs.language == lang) & (pairs.task == task) & (pairs.wording == wording)
        ]
        stats = {"language": lang, "task": task, "wording": wording}
        passed = True
        flag = False
        for role, z in g.groupby("query_name"):
            stats[f"{role}_n"] = len(z)
            stats[f"{role}_strict"] = int(z.strict.sum())
            stats[f"{role}_outside"] = z.outside.mean()
            stats[f"{role}_top_in_colors"] = z.top_in_colors.mean()
            if role == "mover":
                continue
            passed &= z.strict.mean() >= 0.80
            flag |= z.outside.mean() > 0.5 or z.top_in_colors.mean() < 0.5
            if role in "AB":
                t = p.loc[p["query"] == role]
                stats[f"{role}_pairs"] = len(t)
                stats[f"{role}_both"] = int(t.both.sum())
                passed &= t.both.mean() >= 0.75
                group = ["world_id"] if task == "swap" else ["world_id", "order"]
                all_four = z.groupby(group).strict.all()
                stats[f"{role}_four_n"] = len(all_four)
                stats[f"{role}_four_correct"] = int(all_four.sum())
        result.append(dict(stats, point_pass=bool(passed), format_flag=bool(flag)))
    return {
        "qualification": pd.DataFrame(result),
        "pairs": pairs,
        "by-contrast": by_pair.reset_index(),
        "by-direction": directional.reset_index(),
        "accuracy": accuracy.reset_index(),
        "confusion": confusion.reset_index(),
    }


def verify_snapshot(snapshot, revision):
    from experiments import stage_early
    from experiments.download_nemo import verify

    meta = json.loads((snapshot / "snapshot.json").read_text())
    if (
        len(revision) != 40
        or meta["revision"] != revision
        or meta["repo"] != apertus.REPO
        or meta["license_revision"] != apertus.CARD_REV
        or set(meta["files"]) != apertus.FILES
    ):
        raise ValueError("Unexpected checkpoint")
    if revision != apertus.REV:
        stage_early.compare_files(meta["files"])
    for file, entry in meta["files"].items():
        verify(snapshot / file, entry)
    return meta


@torch.inference_mode()
def run(net, tok, rows, out):
    saved = []
    batches = out / "batches"
    batches.mkdir(exist_ok=True)
    for i, batch in enumerate(batched(rows, 48)):
        path = batches / f"{i:04d}.json"
        if not path.exists():
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
            cache.save(path, score(batch, logits))
        for r, s in zip(batch, json.loads(path.read_text()), strict=True):
            saved.append(
                {
                    **{k: v for k, v in r.items() if k != "ids"},
                    **s,
                    "top_in_colors": s["top"] in r["code_ids"],
                    "top_correct": s["top"]
                    == r["code_ids"][r["codes"].index(r["gold"])],
                    "top_text": tok.decode([s["top"]]),
                }
            )
    return pd.DataFrame(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--snapshot", type=Path, default=apertus.DEST)
    parser.add_argument("--revision", default=apertus.REV)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--validate", action="store_true", help="CPU only, validate both splits"
    )
    args = parser.parse_args()
    tok = apertus.tokenizer()
    if args.validate:
        for split in SPLITS:
            rows = prepare(tok, split)
            print(
                split,
                len(rows),
                max(r["tokens"] for r in rows),
                digest(list(worlds(split))),
                flush=True,
            )
        return
    if not args.out:
        parser.error("--out is required for model scoring")
    from transformers import AutoModelForCausalLM

    rows = prepare(tok, args.split)
    meta = verify_snapshot(args.snapshot, args.revision)
    out = args.out
    manifest = {
        "purpose": "exploratory one-object role panel",
        "split": args.split,
        "snapshot": meta,
        "batch": 48,
        "worlds": {s: digest(list(worlds(s))) for s in SPLITS},
        "prompts": digest(rows),
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    check_run(out, manifest, args.resume)
    preflight(out)
    cache.save(out / "worlds.json", list(worlds(args.split)))
    start = perf_counter()
    net = (
        AutoModelForCausalLM.from_pretrained(
            args.snapshot,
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
    raw = run(net, tok, rows, out)
    tmp = out / "raw.parquet.tmp"
    raw.to_parquet(tmp, index=False)
    tmp.replace(out / "raw.parquet")
    tables = summarize(raw)
    for key, frame in tables.items():
        cache.atomic(out / f"{key}.csv", frame.to_csv(index=False))
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
            "prompts": len(raw),
            "passed": None,
            "reason": "Development screen only. Independent validation and bilingual review pending.",
        },
    )
    print(tables["qualification"].to_string(index=False))


if __name__ == "__main__":
    main()
