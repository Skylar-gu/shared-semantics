"""Fixed-site English pilot. Never selects an intervention for transport."""

import json
from collections import defaultdict

import torch

from .cache import atomic, save
from .das import DAS, require_fit
from .evaluate import metrics
from .generate import donors
from .model import inputs, positions
from .patch import at_positions, random_shift
from .pilot import clock, profile
from .score import score

LAYER, SITE = 20, "visibility"


def load_cache(out, lookup):
    vectors = {}
    clean = {}
    for path in sorted((out / "scores").glob("*.json")):
        data = json.loads(path.read_text())
        for rid, pred in zip(data["ids"], data["predictions"], strict=True):
            if rid in lookup:
                clean[lookup[rid]] = pred
    for path in sorted((out / "features").glob("*.pt")):
        data = torch.load(path, map_location="cpu", weights_only=True)
        for rid, x in zip(data["ids"], data["features"], strict=True):
            if rid in lookup:
                key = lookup[rid]
                for i, layer in enumerate(data["layers"]):
                    for j, site in enumerate(data["sites"]):
                        vectors[key[0], key[1], layer, site] = x[i, j]
    if set(clean) != set(lookup.values()):
        raise ValueError("Complete behavior run required")
    return clean, vectors


def panel(ids, queries):
    return [(w, v, q) for w in ids for v in (False, True) for q in queries]


def run(net, tok, rows, out, seed, train):
    matches = donors(seed)
    ids = list(matches)
    fit, dev = ids[:64], ids[64:]
    data = {
        (r["world_id"], r["visible"], r["query"]): r
        for r in rows
        if r["language"] == "en" and r["template"] == "explicit"
    }
    clean, vectors = load_cache(out, {r["render_id"]: k for k, r in data.items()})

    def predict(keys, layer, site, transform):
        batch = [data[k] for k in keys]
        with at_positions(net.model.layers[layer], positions(batch, site), transform):
            logits = (
                net(**inputs(batch, tok, net.device), logits_to_keep=1)
                .logits[:, -1]
                .float()
            )
        return logits

    def donor(keys, layer, site, flip, matched):
        return (
            torch.stack(
                [
                    vectors[matches[w] if matched else w, v ^ flip, layer, site]
                    for w, v, _ in keys
                ]
            )
            .to(net.device)
            .float()
        )

    def delta(keys):
        return donor(keys, LAYER, SITE, True, True) - donor(
            keys, LAYER, SITE, False, True
        )

    def evaluate(keys, logits, matched):
        batch = [data[k] for k in keys]
        for (w, v, q), r, s in zip(keys, batch, score(batch, logits), strict=True):
            d = matches[w] if matched else w
            other = data[w, not v, q]
            correct = all(clean[d, b, "observer"]["correct"] for b in (True, False))
            yield dict(
                world_id=w,
                render_id=r["render_id"],
                donor=d,
                visible=v,
                query=q,
                clean=clean[w, v, q]["pred"],
                gold=r["gold"],
                cf_gold=other["gold"],
                donor_ok=correct,
                donor_code=data[d, not v, "observer"]["gold"],
                **s,
            )

    if not (out / "localize.json").exists():
        localization = {}
        with torch.no_grad():
            for layer in (10, 20, 30, 40):
                for site in ("visibility", "event_end", "final"):
                    # Output swaps only apply to the same question.
                    qs = ["observer"] if site == "final" else ["observer", "physical"]
                    keys = panel(dev[:8], qs)
                    patch = donor(keys, layer, site, True, False)
                    logits = predict(keys, layer, site, lambda h, patch=patch: patch)
                    records = list(evaluate(keys, logits, False))
                    localization[f"{layer}_{site}"] = {
                        "metrics": metrics(records),
                        "rows": records,
                    }
        save(out / "localize.json", localization)
    if not train or (out / "smoke.json").exists():
        return
    results = {}
    for rank in [1, 4]:
        checkpoint = out / f"rank{rank}.pt"
        module = DAS(net.config.hidden_size, rank, seed).to(net.device)
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            module.load_state_dict(state["model"])
        else:
            opt = torch.optim.AdamW(module.parameters(), lr=1e-3, weight_decay=0)
            history = []
            torch.cuda.reset_peak_memory_stats()
            start = clock()
            total = 0
            for step in range(8):
                keys = panel(fit[4 * step : 4 * step + 4], ["observer"])
                # Add one unchanged question in each direction per update.
                keys.extend(
                    panel([fit[4 * step]], ["physical" if step % 2 else "mover"])
                )
                require_fit([x for w, _, _ in keys for x in (w, matches[w])], fit)
                opt.zero_grad()
                losses = []
                for k in keys:
                    diff = delta([k])
                    logits = predict(
                        [k],
                        LAYER,
                        SITE,
                        lambda h, module=module, diff=diff: module(h, diff),
                    )
                    w, v, q = k
                    row = data[w, not v, q]
                    target = row["code_ids"][row["codes"].index(row["gold"])]
                    loss = -logits.log_softmax(-1)[0, target]
                    (loss / len(keys)).backward()
                    losses.append(loss.detach())
                    total += data[k]["tokens"]
                grad = module.A.grad.norm().item()
                if not 0 < grad < float("inf") or any(
                    p.grad is not None for p in net.parameters()
                ):
                    raise RuntimeError("Invalid training gradients")
                opt.step()
                history.append(
                    {
                        "step": step,
                        "loss": torch.stack(losses).mean().item(),
                        "grad": grad,
                    }
                )
            state = {
                "rank": rank,
                "layer": LAYER,
                "site": SITE,
                "seed": seed,
                "fit": fit[:32],
                "manifest": json.loads((out / "manifest.json").read_text())["config"],
                "trace": history,
                "profile": profile(start, total),
                "model": module.state_dict(),
            }
            atomic(checkpoint, state)
        rng = torch.Generator(device=net.device).manual_seed(seed)
        records = defaultdict(list)
        keys = panel(dev, ["observer", "physical", "mover", "unrelated"])
        with torch.no_grad():
            for offset in range(0, len(keys), 32):
                batch = keys[offset : offset + 32]
                diff = delta(batch)
                shift = module(torch.zeros_like(diff), diff)
                for name, change in [
                    ("das", shift),
                    ("identity", torch.zeros_like(shift)),
                    ("random", random_shift(shift, rng)),
                ]:
                    logits = predict(
                        batch,
                        LAYER,
                        SITE,
                        lambda h, change=change: (h.float() + change).to(h.dtype),
                    )
                    for r, norm in zip(
                        evaluate(batch, logits, True),
                        change.norm(dim=1).tolist(),
                        strict=True,
                    ):
                        records[name].append(dict(r, patch_norm=norm))
        save(out / f"dev_rank{rank}.json", records)
        results[rank] = {
            "trace": state["trace"],
            "profile": state["profile"],
            "metrics": {k: metrics(v) for k, v in records.items()},
        }
        print(rank, results[rank], flush=True)
    save(out / "smoke.json", results)
