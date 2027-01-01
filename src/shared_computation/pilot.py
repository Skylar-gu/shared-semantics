"""Resumable behavioral pilot and hardware sanity checks."""

import json
import shutil
import time

import pandas as pd
import torch

from .cache import atomic, capture, save
from .das import DAS
from .model import inputs, positions
from .patch import at_positions
from .score import score


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def profile(start, n):
    seconds = clock() - start
    return {
        "seconds": seconds,
        "tokens_per_second": n / seconds,
        "allocated": torch.cuda.max_memory_allocated(),
        "reserved": torch.cuda.max_memory_reserved(),
    }


def benchmark(model, tok, rows, seed):
    data = inputs(rows[:2], tok, model.device)
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    with torch.no_grad():
        full = model(**data).logits[:, -1].clone()
        small = model(**data, logits_to_keep=1).logits[:, -1]
        with at_positions(model.model.layers[20], [-1, -1], lambda h: h):
            noop = model(**data, logits_to_keep=1).logits[:, -1]
    result = {
        "inference": profile(start, data["attention_mask"].sum().item() * 3),
        "max_diff": (full - small).abs().max().item(),
        "noop": (noop - small).abs().max().item(),
        "das": [],
    }
    print(result, flush=True)
    torch.testing.assert_close(small, noop, rtol=0, atol=0)
    torch.testing.assert_close(small, full, rtol=0, atol=0.25)
    row = rows[0]
    pair = [
        row,
        next(
            r
            for r in rows
            if r["world_id"] == row["world_id"]
            and r["language"] == row["language"]
            and r["query"] == row["query"]
            and r["template"] == row["template"]
            and r["visible"] != row["visible"]
        ),
    ]
    for i in [4, 20, 42]:
        with torch.no_grad(), capture(model, pair, [i], ["visibility"]) as values:
            model(**inputs(pair, tok, model.device), logits_to_keep=1)
        delta = values[0][1] - values[0][0]
        module = DAS(model.config.hidden_size, 4, seed).to(model.device)
        torch.cuda.reset_peak_memory_stats()
        start = clock()
        with at_positions(
            model.model.layers[i],
            positions([row], "visibility"),
            lambda h, module=module, delta=delta: module(h, delta),
        ):
            logits = (
                model(**inputs([row], tok, model.device), logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
        target = pair[1]["code_ids"][pair[1]["codes"].index(pair[1]["gold"])]
        loss = -logits.log_softmax(-1)[0, target]
        mid = clock()
        loss.backward()
        stats = profile(start, row["tokens"])
        grad = module.A.grad.norm().item()
        if not (0 < grad < float("inf")) or any(
            p.grad is not None for p in model.parameters()
        ):
            raise RuntimeError("Bad gradient")
        result["das"].append(
            dict(
                layer=i,
                gradient=grad,
                forward=mid - start,
                backward=stats["seconds"] - (mid - start),
                **stats,
            )
        )
    return result


def summarize(records, out):
    frame = pd.DataFrame(records)
    for k in frame:
        if isinstance(frame[k].iloc[0], (dict, list)):
            frame[k] = frame[k].apply(json.dumps)
    atomic(out / "behavior.csv", frame.to_csv(index=False))
    groups = []
    for (template, lang, q), x in frame.groupby(["template", "language", "query"]):
        pairs = x.pivot(index="world_id", columns="visible", values="correct")
        if len(pairs) != 96 or pairs.isna().any().any():
            raise ValueError("incomplete pairs")
        groups.append(
            {
                "template": template,
                "language": lang,
                "query": q,
                "n": len(x),
                "accuracy": x.correct.mean(),
                "unseen": pairs[False].mean(),
                "seen": pairs[True].mean(),
                "both": int(pairs.all(axis=1).sum()),
                "outside": x.outside.mean(),
            }
        )
    table = pd.DataFrame(groups)
    atomic(out / "summary.csv", table.to_csv(index=False))
    sub = table[
        (table.template == "explicit") & table["query"].isin(["observer", "physical"])
    ]
    print(sub.to_string(index=False), flush=True)
    return bool(
        (sub.accuracy >= 0.8).all()
        and (sub[sub["query"] == "observer"].both >= 72).all()
    )


@torch.no_grad()
def behavior(model, tok, rows, cfg, out):
    layers = [0, 5, 10, 15, 20, 25, 30, 35, 40, 47]
    sites = ["visibility", "event_end", "final"]
    n = cfg["batch"]
    ordered = sorted(
        rows,
        key=lambda r: (
            r["template"] != "explicit",
            r["query"] != "observer",
            r["query"] != "physical",
            r["tokens"],
        ),
    )
    records = []
    for folder in ["features", "scores"]:
        (out / folder).mkdir(exist_ok=True)
    for i in range(0, len(rows), n):
        batch = ordered[i : i + n]
        shard = out / "scores" / f"{i:05}.json"
        path = out / "features" / f"{i:05}.pt"
        ids = [r["render_id"] for r in batch]
        extract = batch[0]["query"] == "observer"
        if any((r["query"] == "observer") != extract for r in batch):
            raise ValueError("batch size must divide observer count")
        if not shard.exists() or (extract and not path.exists()):
            estimate = (
                len(batch) * len(layers) * len(sites) * model.config.hidden_size * 2
                if extract
                else 0
            )
            if shutil.disk_usage(out).free < 10**10 + estimate:
                raise RuntimeError("Low disk space")
            data = inputs(batch, tok, model.device)
            torch.cuda.reset_peak_memory_stats()
            start = clock()
            with capture(model, batch, layers if extract else [], sites) as values:
                logits = model(**data, logits_to_keep=1).logits[:, -1]
            predictions = score(batch, logits)
            stats = profile(start, sum(r["tokens"] for r in batch))
            if extract:
                atomic(
                    path,
                    {
                        "ids": ids,
                        "layers": layers,
                        "sites": sites,
                        "features": torch.stack(values, dim=1).cpu(),
                    },
                )
            save(
                shard,
                {
                    "ids": ids,
                    "predictions": predictions,
                    "profile": stats,
                    "estimated": estimate,
                    "actual": path.stat().st_size if extract else 0,
                },
            )
        part = json.loads(shard.read_text())
        if ids != part["ids"]:
            raise ValueError("shard ID mismatch")
        records.extend(
            dict({k: v for k, v in r.items() if k != "ids"}, **s)
            for r, s in zip(batch, part["predictions"], strict=True)
        )
        if i % 288 == 0:
            print(i, part["profile"], flush=True)
    return summarize(records, out)
