"""Post hoc same-world diagnostic. Neither template passed the behavior gate."""

import json
from contextlib import ExitStack
from pathlib import Path

import torch

from shared_computation import cache, model, pilot
from shared_computation.patch import at_positions, random_shift
from shared_computation.score import encode, score

if __package__:
    from . import kiswahili
else:
    import kiswahili

LAYER = 20
SITES = [f"repair{i}" for i in range(6)]
QUERIES = ("observer", "physical")
ARMS = ("matched", "identity", "random", "opposite")


def panels(seed=30):
    return [
        r
        for r in kiswahili.panels(seed)
        if r["query"] in QUERIES and r["template"] in ("original-en", "short-en")
    ]


def prepare(rows, tok):
    for i in range(0, len(rows), 128):
        encode(rows[i : i + 128], tok, 512)
    data = {}
    for r in rows:
        positions = r["positions"]
        start, end = positions["visibility"], positions["event_end"]
        suffix = "iona" if r["visible"] else "ona"
        if (
            end - start + 1 != len(SITES)
            or tok.decode(r["ids"][start : end + 1]) != suffix + " kitendo hicho.\n"
        ):
            raise ValueError("Unexpected visibility span or question overlap")
        positions.update(zip(SITES, range(start, end + 1), strict=True))
        data[r["world_id"], r["visible"], r["query"], r["template"]] = r
    worlds = sorted({r["world_id"] for r in rows})
    if len(data) != len(rows) or len(rows) != 8 * len(worlds):
        raise ValueError("Incomplete paired inputs")
    pairs = []
    for w in worlds:
        for v in (False, True):
            for q in QUERIES:
                short, original = [
                    data[w, v, q, t] for t in ("short-en", "original-en")
                ]
                for r in (short, original):
                    prefix = data[w, v, "observer", r["template"]]
                    if (
                        r["ids"][: r["positions"]["event_end"] + 1]
                        != prefix["ids"][: prefix["positions"]["event_end"] + 1]
                    ):
                        raise ValueError("Question changes pre-query prefix")
                if (
                    short["gold"] != original["gold"]
                    or short["ids"][short["positions"]["visibility"] :]
                    != original["ids"][original["positions"]["visibility"] :]
                ):
                    raise ValueError("Mismatched donor and recipient")
                pairs.append((short, original))
    return pairs


def interventions(short, original, generator):
    """Inputs ordered by world, visibility and question. Use only observer vectors."""
    recipient, donor = short[::2].float(), original[::2].float()
    shift = donor - recipient
    wrong = donor.reshape(-1, 2, *donor.shape[1:]).flip(1).reshape_as(donor)
    return {
        "matched": donor.repeat_interleave(2, dim=0),
        "identity": torch.zeros_like(short, dtype=torch.float32),
        "random": random_shift(shift, generator).repeat_interleave(2, dim=0),
        "opposite": wrong.repeat_interleave(2, dim=0),
    }


def _predict(net, tok, batch, arm, edit):
    with ExitStack() as stack:
        for i, site in enumerate(SITES):

            def transform(h, value=edit[:, i]):
                return value if arm in ("matched", "opposite") else h.float() + value

            stack.enter_context(
                at_positions(
                    net.model.layers[LAYER], model.positions(batch, site), transform
                )
            )
        return net(**model.inputs(batch, tok, net.device), logits_to_keep=1).logits[
            :, -1
        ]


def _clean(net, tok, batch):
    with cache.capture(net, batch, [LAYER], SITES) as vectors:
        logits = net(**model.inputs(batch, tok, net.device), logits_to_keep=1).logits[
            :, -1
        ]
    return score(batch, logits), vectors[0]


def _batch(net, tok, pairs, seed):
    short, original = zip(*pairs, strict=True)
    reference, donors = _clean(net, tok, original)
    baseline, recipients = _clean(net, tok, short)
    edits = interventions(
        recipients, donors, torch.Generator(device=net.device).manual_seed(seed)
    )
    records = []
    for r, s, b, d in zip(short, original, baseline, reference, strict=True):
        records.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "world_id",
                        "render_id",
                        "visible",
                        "query",
                        "prompt_checksum",
                        "gold",
                        "codes",
                        "positions",
                        "tokens",
                        "code_ids",
                    )
                },
                "reference_id": s["render_id"],
                "reference_checksum": s["prompt_checksum"],
                "reference": d,
                "baseline": b,
            }
        )
    for arm, edit in edits.items():
        logits = _predict(net, tok, short, arm, edit)
        shift = edit - recipients.float() if arm in ("matched", "opposite") else edit
        for row, s, norms in zip(
            records, score(short, logits), shift.norm(dim=-1).tolist(), strict=True
        ):
            row[arm] = {**s, "token_norms": norms}
    return records


def summarize(rows):
    results = {}
    for q in QUERIES:
        groups = {(r["world_id"], r["visible"]): r for r in rows if r["query"] == q}
        worlds = {w for w, _ in groups}
        if len(groups) != 2 * len(worlds) or len(groups) != sum(
            r["query"] == q for r in rows
        ):
            raise ValueError("Unpaired predictions")
        changed = sum(
            groups[w, False]["gold"] != groups[w, True]["gold"] for w in worlds
        )
        if changed != (len(worlds) if q == "observer" else 0):
            raise ValueError("Wrong question denominator")
        result = {"pairs": len(worlds), "changed_pairs": changed}
        for arm in ("baseline", "reference", *ARMS):
            summary = {
                "both": sum(
                    all(groups[w, v][arm]["correct"] for v in (False, True))
                    for w in worlds
                )
            }
            for name, flag in (("all", None), ("seen", True), ("missed", False)):
                subset = [
                    r for r in groups.values() if flag is None or r["visible"] == flag
                ]
                eligible = [
                    r
                    for r in subset
                    if not r["baseline"]["correct"] and r["reference"]["correct"]
                ]
                summary[name] = {
                    "n": len(subset),
                    "correct": sum(r[arm]["correct"] for r in subset),
                    "wrong_to_right": sum(
                        not r["baseline"]["correct"] and r[arm]["correct"]
                        for r in subset
                    ),
                    "right_to_wrong": sum(
                        r["baseline"]["correct"] and not r[arm]["correct"]
                        for r in subset
                    ),
                    "preserved": sum(
                        r[arm]["pred"] == r["baseline"]["pred"] for r in subset
                    ),
                    "eligible": len(eligible),
                    "rescued": sum(r[arm]["correct"] for r in eligible),
                    "mean_outside": sum(r[arm]["outside"] for r in subset)
                    / len(subset),
                }
            result[arm] = summary
        results[q] = result
    return results


@torch.no_grad()
def run(net, tok, out, seed=30):
    out = Path(out)
    folder = out / "repair"
    folder.mkdir(exist_ok=True, parents=True)
    pairs = prepare(panels(seed), tok)
    if len(pairs) != 384:
        raise ValueError("Expect 96 pilot worlds")
    torch.cuda.reset_peak_memory_stats()
    start = pilot.clock()
    tokens = 0
    records = []
    for i in range(0, len(pairs), 16):
        batch = pairs[i : i + 16]
        path = folder / f"{i:04d}.json"
        if not path.exists():
            saved = _batch(net, tok, batch, seed + i)
            cache.save(path, saved)
            tokens += sum((1 + len(ARMS)) * s["tokens"] + d["tokens"] for s, d in batch)
            if i == 0:
                cache.save(folder / "first.profile", pilot.profile(start, tokens))
        saved = json.loads(path.read_text())
        for r, (s, d) in zip(saved, batch, strict=True):
            if (r["render_id"], r["prompt_checksum"], r["reference_checksum"]) != (
                s["render_id"],
                s["prompt_checksum"],
                d["prompt_checksum"],
            ):
                raise ValueError("Mismatched repair shard")
        records.extend(saved)
    results = summarize(records)
    cache.save(out / "repair-summary.json", results)
    status = {
        "profile": pilot.profile(start, tokens),
        "prompts": 2 * len(pairs),
        "layer": LAYER,
        "span_tokens": len(SITES),
        "path": "repair-summary.json",
        "post_hoc": True,
        "max_tokens": max(r["tokens"] for pair in pairs for r in pair),
    }
    cache.save(out / "repair-status.json", status)
    return status
