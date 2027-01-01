"""One-move English development replication on the pinned local NeMo checkpoint."""

import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from shared_computation import cache, model, pilot
from shared_computation.clause import align, development_panel
from shared_computation.cli import digest
from shared_computation.patch import at_positions, random_shift
from shared_computation.render import render
from shared_computation.score import encode, score
from shared_computation.selective import QUERIES, Assay, objective, project
from shared_computation.smoke import panel
from shared_computation.splits import build_split, visibility_pairs

if __package__:
    from . import calibration
else:
    import calibration

LAYER_GRID = (8, 16, 24, 32)
ROOT = Path("data/models/nemo")
SEED = 30
CONFIG = {
    "model": "mistralai/Mistral-Nemo-Instruct-2407",
    "revision": "04d8a90549d23fc6bd7f642064003592df51e9b3",
    "seed": SEED,
    "grid": list(LAYER_GRID),
    "language": "en",
    "rank": 1,
    "scale": 1.0,
    "batch": 32,
    "microbatch": 8,
    "updates": 32,
    "lr": 1e-3,
    "queries": QUERIES,
    "fix_mistral_regex": True,
    "pad": "eos",
    "max_tokens": 512,
}
ARMS = ("trained", "full", "identity", "random", "reverse")


def panels():
    one = [
        w for w in build_split(SEED, "fit") if len(w["variants"]["0"]["events"]) == 1
    ]
    result = {}
    for name, worlds in (("localize", one[64:96]), ("train", one[:64])):
        matches = {
            p["recipient_world"]: p["donor_world"]
            for p in visibility_pairs(worlds, "en", "en")
        }
        rows = [
            render(w, "en", "explicit", q, v)
            for w in worlds
            for v in (False, True)
            for q in QUERIES
        ]
        result[name] = worlds, matches, rows
    for name, (worlds, matches, rows) in (
        ("dev", development_panel(SEED)),
        ("fresh", calibration.challenge()),
    ):
        result[name] = worlds, matches, [r for r in rows if r["language"] == "en"]
    return result


def tokenizer():
    tok = AutoTokenizer.from_pretrained(
        str(ROOT),
        local_files_only=True,
        use_fast=True,
        padding_side="left",
        fix_mistral_regex=True,
    )
    tok.pad_token = tok.eos_token
    return tok


def prepare(rows, tok):
    for i in range(0, len(rows), 128):
        encode(rows[i : i + 128], tok, 512)
    sites = align(rows)
    prefixes = {}
    for r in rows:
        a, b = r["positions"]["visibility"], r["positions"]["event_end"]
        expected = " sees this move.\n" if r["visible"] else " see this move.\n"
        if len(sites) != 4 or tok.decode(r["ids"][a : b + 1]) != expected:
            raise ValueError("Unaligned NeMo clause")
        prefix = r["ids"][: b + 1]
        if prefixes.setdefault((r["world_id"], r["visible"]), prefix) != prefix:
            raise ValueError("Question changes pre-query prefix")
    return sites


class NemoAssay(Assay):
    """Capture all requested blocks in one clean pass and select one for forward()."""

    @torch.no_grad()
    def __init__(self, net, tok, records, layers):
        self.net, self.tok = net, tok
        self.worlds, self.matches, rows = records
        self.sites = prepare(rows, tok)
        self.data = {(r["world_id"], r["visible"], r["query"]): r for r in rows}
        self.keys = panel(list(self.matches), QUERIES)
        if set(self.keys) != set(self.data) or len(self.keys) != len(rows):
            raise ValueError("Unpaired inputs")
        self.clean = {}
        self.blocks = {layer: {} for layer in layers}
        self.tokens = 0
        for i in range(0, len(rows), 32):
            keys = self.keys[i : i + 32]
            batch = [self.data[k] for k in keys]
            with cache.capture(net, batch, layers, self.sites) as features:
                logits = net(
                    **model.inputs(batch, tok, net.device), logits_to_keep=1
                ).logits[:, -1]
            self.clean.update(zip(keys, score(batch, logits), strict=True))
            self.tokens += sum(r["tokens"] for r in batch)
            for layer, x in zip(layers, features, strict=True):
                for key, h in zip(keys[::4], x[::4], strict=True):
                    self.blocks[layer][key[:2]] = h.float().clone()
        self.select(layers[0])

    def select(self, layer):
        self.layer = layer
        self.vectors = self.blocks[layer]

    def forward(self, keys, shift):
        batch = [self.data[k] for k in keys]
        self.tokens += sum(r["tokens"] for r in batch)
        with ExitStack() as stack:
            for j, site in enumerate(self.sites):

                def change(h, delta=shift[:, j]):
                    return (h.float() + delta).to(h.dtype)

                stack.enter_context(
                    at_positions(
                        self.net.model.layers[self.layer],
                        model.positions(batch, site),
                        change,
                    )
                )
            return (
                self.net(
                    **model.inputs(batch, self.tok, self.net.device), logits_to_keep=1
                )
                .logits[:, -1]
                .float()
            )


def clean_metrics(task):
    count = len(task.worlds)
    result = {"worlds": count}
    for q in QUERIES:
        groups = [[task.clean[w, v, q] for v in (False, True)] for w in task.matches]
        result[q] = {
            "correct": sum(p["correct"] for g in groups for p in g),
            "both": sum(all(p["correct"] for p in g) for g in groups),
            "mean_outside": sum(p["outside"] for g in groups for p in g) / (2 * count),
        }
    result["passed"] = (
        result["observer"]["both"] >= 0.75 * count
        and min(result[q]["correct"] for q in ("observer", "physical"))
        >= 0.8 * 2 * count
    )
    return result


def select(metrics):
    # All candidates share the same clean donors and recipients.
    if len({s["eligible"] for s in metrics.values()}) != 1 or set(metrics) != set(
        LAYER_GRID
    ):
        raise ValueError("Unmatched candidate blocks")
    return max(
        metrics,
        key=lambda layer: (metrics[layer]["joint"], metrics[layer]["hits"], -layer),
    )


def joint(rows):
    groups = {(r["world_id"], r["visible"], r["query"]): r for r in rows}
    return sum(
        r["donor_ok"]
        and r["clean"] == r["gold"]
        and r["pred"] == r["cf_gold"]
        and all(
            groups[w, v, q]["pred"] == groups[w, v, q]["clean"] for q in QUERIES[1:]
        )
        for (w, v, query), r in groups.items()
        if query == "observer"
    )


def measure(task, folder, arm, basis=None):
    def edit(keys, i):
        delta = task.delta(keys)
        if arm == "full":
            return delta
        dx = project(delta, basis)
        if arm == "identity":
            return torch.zeros_like(dx)
        if arm == "reverse":
            return -dx
        if arm == "random":
            noise = random_shift(
                dx[::4], torch.Generator(device=dx.device).manual_seed(SEED + i)
            )
            return noise.repeat_interleave(4, dim=0)
        if arm != "trained":
            raise ValueError("Unknown arm")
        return dx

    s = calibration.evaluate(task, "en", folder, arm, edit)
    rows = [
        r
        for i in range(0, len(task.keys), 32)
        for r in json.loads((folder / f"{arm}_{i:04d}.json").read_text())
    ]
    s["joint"] = joint(rows)
    return s


def fit(task, folder):
    path = folder / "basis.pt"
    meta = {
        "layer": task.layer,
        "sites": task.sites,
        "config": CONFIG,
        "fit_hash": digest(task.worlds),
    }
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if any(state[k] != v for k, v in meta.items()):
            raise ValueError("Incompatible NeMo basis")
        return state
    mean = F.normalize(
        torch.stack(
            [task.vectors[w, True] - task.vectors[w, False] for w in task.matches]
        ).mean(0),
        dim=-1,
    )
    basis = torch.nn.Parameter(mean.clone())
    optim = torch.optim.AdamW([basis], lr=CONFIG["lr"], weight_decay=0)
    trace = []
    if len(task.keys) != 16 * CONFIG["updates"]:
        raise ValueError("Expected 32 paired updates")
    for start in range(0, len(task.keys), 16):
        optim.zero_grad(set_to_none=True)
        losses = []
        for i in (start, start + 8):
            keys = task.keys[i : i + 8]
            logits = task.forward(keys, project(task.delta(keys), basis))
            ids = torch.tensor(
                [task.data[k]["code_ids"] for k in keys], device=logits.device
            )
            target = torch.tensor(
                [
                    task.data[w, v, q]["codes"].index(task.data[w, not v, q]["gold"])
                    for w, v, q in keys[::4]
                ],
                device=logits.device,
            )
            ref = torch.tensor(
                [task.clean[k]["logits"] for k in keys if k[2] != "observer"],
                device=logits.device,
            )
            loss, ce, kl = objective(logits.gather(1, ids), target, ref)
            (loss / 2).backward()
            losses.append(torch.stack([loss.detach(), ce.detach(), kl.detach()]))
        grad = basis.grad.norm().item()
        if not (0 < grad < float("inf")) or any(
            p.grad is not None for p in task.net.parameters()
        ):
            raise RuntimeError("Invalid NeMo gradient")
        optim.step()
        loss, ce, kl = torch.stack(losses).mean(dim=0).tolist()
        trace.append(
            {"step": len(trace) + 1, "loss": loss, "ce": ce, "kl": kl, "gradient": grad}
        )
    state = {
        **meta,
        "trace": trace,
        "mean": mean.cpu(),
        "trained": F.normalize(basis.detach(), dim=-1).cpu(),
    }
    cache.atomic(path, state)
    return state


def run(net, tok, records, out, status):
    results = status["results"]
    selected = None
    basis = None
    for name, data in records.items():
        folder = out / name
        folder.mkdir(exist_ok=True)
        cache.save(folder / "worlds.json", data[0])
        torch.cuda.reset_peak_memory_stats()
        start = pilot.clock()
        task = NemoAssay(
            net, tok, data, LAYER_GRID if name == "localize" else [selected]
        )
        clean = clean_metrics(task)
        cache.save(
            folder / "clean.json",
            [{**task.data[k], **task.clean[k]} for k in task.keys],
        )
        r = {"clean": clean}
        print(name, "clean", clean, flush=True)
        if name == "localize":
            trials = {}
            for layer in LAYER_GRID:
                task.select(layer)
                trials[layer] = measure(task, folder / f"block{layer}", "full")
            selected = select(trials)
            r.update(selected=selected, trials=trials)
        elif name == "train":
            state = fit(task, folder)
            basis = state["trained"].to(net.device)
            r.update(layer=selected, trace=state["trace"], sites=state["sites"])
        else:
            trials = {a: measure(task, folder, a, basis) for a in ARMS}
            shams = [trials[a] for a in ("identity", "random", "reverse")]
            passed = clean["passed"] and calibration.passes(trials["trained"], shams)
            r.update(layer=selected, trials=trials, passed=passed)
        r["profile"] = pilot.profile(start, task.tokens)
        results[name] = r
        print(name, r, flush=True)
        cache.save(out / "status.json", status)
    status["passed"] = all(r["clean"]["passed"] for r in results.values()) and all(
        results[k]["passed"] for k in ("dev", "fresh")
    )
    status["reason"] = (
        "English one-move development replication only. Treat failed clean gates as diagnostic."
    )
    cache.save(out / "status.json", status)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    snapshot = ROOT / "snapshot.json"
    info = json.loads(snapshot.read_text())
    if (info["repo"], info["revision"]) != (CONFIG["model"], CONFIG["revision"]):
        raise ValueError("Wrong NeMo checkpoint")
    os.environ["QWEN_PATH"] = str(ROOT.resolve())
    records = panels()
    status = calibration.start(
        args,
        CONFIG,
        [Path(__file__), Path(calibration.__file__), snapshot],
        {k: digest(x) for k, x in records.items()},
    )
    tok = tokenizer()
    torch.manual_seed(SEED)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 44_000_000_000 / torch.cuda.get_device_properties(0).total_memory)
    )
    net = model.load(CONFIG)
    run(net, tok, records, args.out, status)


if __name__ == "__main__":
    main()
