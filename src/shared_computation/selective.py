"""Per-position rank-one fits and matched development experiments."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from . import model
from .cache import atomic, capture, save
from .clause import align, development_panel
from .cli import check_run, digest, preflight
from .das import require_fit
from .patch import at_positions, random_shift
from .pilot import clock, profile
from .render import render
from .score import encode, score
from .smoke import panel
from .splits import build_split, visibility_pairs

LAYER = 20
QUERIES = ["observer", "unrelated", "physical", "mover"]


def training_panel(seed, language, queries=QUERIES[:2]):
    worlds = [
        w for w in build_split(seed, "fit") if len(w["variants"]["0"]["events"]) == 1
    ][:64]
    matches = {
        r["recipient_world"]: r["donor_world"]
        for r in visibility_pairs(worlds, language, language)
    }
    rows = [
        render(w, language, "explicit", q, v)
        for w in worlds
        for v in (False, True)
        for q in queries
    ]
    return worlds, matches, rows


def project(delta, basis):
    # Each semantic site has an independent 1-D orthonormal basis.
    u = F.normalize(basis.float(), dim=-1)
    return (delta.detach().float() * u).sum(-1, keepdim=True) * u


def objective(logits, targets, clean_controls):
    # Average over edits, summing preservation losses across control questions.
    grouped = logits.reshape(len(targets), -1, logits.shape[-1])
    ce = F.cross_entropy(grouped[:, 0], targets)
    kl = F.kl_div(
        grouped[:, 1:].log_softmax(-1),
        clean_controls.reshape_as(grouped[:, 1:]).softmax(-1),
        reduction="batchmean",
    )
    return ce + 2 * kl, ce, kl


class Assay:
    def __init__(self, net, tok, records, lang, queries):
        self.net, self.tok = net, tok
        self.worlds, self.matches, rows = records
        selected = [r for r in rows if r["language"] == lang and r["query"] in queries]
        for offset in range(0, len(selected), 128):
            encode(selected[offset : offset + 128], tok, 512)
        self.sites = align(selected)
        self.data = {(r["world_id"], r["visible"], r["query"]): r for r in selected}
        self.keys = panel(list(self.matches), queries)
        if len(selected) != len(self.keys) or set(self.data) != set(self.keys):
            raise ValueError("Unmatched or duplicate inputs")
        self.clean = {}
        self.vectors = {}
        with torch.no_grad():
            for i in range(0, len(self.keys), 32):
                keys = self.keys[i : i + 32]
                batch = [self.data[k] for k in keys]
                with capture(net, batch, [LAYER], self.sites) as features:
                    logits = net(
                        **model.inputs(batch, tok, net.device), logits_to_keep=1
                    ).logits[:, -1]
                self.clean.update(zip(keys, score(batch, logits), strict=True))
                for (w, v, q), x in zip(keys, features[0], strict=True):
                    if q == "observer":
                        self.vectors[w, v] = x.detach().float().clone()

    def delta(self, keys):
        return torch.stack(
            [
                self.vectors[self.matches[w], not v] - self.vectors[self.matches[w], v]
                for w, v, _ in keys
            ]
        )

    def forward(self, keys, shift):
        batch = [self.data[k] for k in keys]
        if shift.shape[:2] != (len(batch), len(self.sites)):
            raise ValueError("Mismatched intervention shape")
        with ExitStack() as stack:
            for j, site in enumerate(self.sites):

                def change(h, dx=shift[:, j]):
                    return (h.float() + dx).to(h.dtype)

                stack.enter_context(
                    at_positions(
                        self.net.model.layers[LAYER],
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


def fit(net, tok, lang, seed, out, cfg, protect_all=False):
    dest = out / "basis.pt"
    if dest.exists():
        return torch.load(dest, map_location="cpu", weights_only=True)
    queries = QUERIES if protect_all else QUERIES[:2]
    stride = len(queries)
    batch_size = 4 * stride
    records = training_panel(seed, lang, queries)
    worlds, matches, _ = records
    allowed = {w["world_id"] for w in build_split(seed, "fit")}
    require_fit([*matches, *matches.values()], allowed)
    task = Assay(net, tok, records, lang, queries)
    mean = F.normalize(
        torch.stack(
            [task.vectors[w, True] - task.vectors[w, False] for w in matches]
        ).mean(0),
        dim=-1,
    )
    basis = torch.nn.Parameter(mean.clone())
    optimizer = torch.optim.AdamW([basis], lr=1e-3, weight_decay=0)
    trace = []
    torch.cuda.reset_peak_memory_stats()
    start = clock()
    for i in range(0, len(task.keys), batch_size):
        keys = task.keys[i : i + batch_size]
        optimizer.zero_grad(set_to_none=True)
        logits = task.forward(keys, project(task.delta(keys), basis))
        ids = torch.tensor([task.data[k]["code_ids"] for k in keys], device=net.device)
        target = torch.tensor(
            [
                task.data[w, v, q]["codes"].index(task.data[w, not v, q]["gold"])
                for w, v, q in keys[::stride]
            ],
            device=net.device,
        )
        ref = torch.tensor(
            [task.clean[k]["logits"] for k in keys if k[2] != "observer"],
            device=net.device,
        )
        loss, ce, kl = objective(logits.gather(1, ids), target, ref)
        loss.backward()
        grad = basis.grad.norm().item()
        if not (0 < grad < float("inf")) or any(
            p.grad is not None for p in net.parameters()
        ):
            raise RuntimeError(f"Bad gradient at update {i // batch_size}: {grad}")
        optimizer.step()
        trace.append(
            {
                "update": i // batch_size,
                "loss": loss.item(),
                "ce": ce.item(),
                "kl": kl.item(),
                "gradient": grad,
            }
        )
    state = {
        "mean": mean.cpu(),
        "trained": F.normalize(basis.detach(), dim=-1).cpu(),
        "trace": trace,
        "profile": profile(start, sum(r["tokens"] for r in task.data.values())),
        "layer": LAYER,
        "sites": task.sites,
        "language": lang,
        "rank": 1,
        "queries": queries,
        "seed": seed,
        "config": cfg,
        "worlds": [w["world_id"] for w in worlds],
        "fit_hash": digest(worlds),
    }
    atomic(dest, state)
    save(
        out / "fit.json",
        {k: v for k, v in state.items() if not isinstance(v, torch.Tensor)},
    )
    return state


def match_norm(shift, reference):
    """Preserve the relative allocation of the shift across positions."""
    length = shift.flatten(1).norm(dim=1)
    if not torch.all(length > 0):
        raise ValueError("A zero vector has no direction")
    scale = reference.flatten(1).norm(dim=1) / length
    return shift * scale[:, None, None]


@torch.no_grad()
def evaluate(task, state, folder, arms, queries):
    folder.mkdir(exist_ok=True, parents=True)
    if task.sites != state["sites"]:
        raise ValueError("Incompatible semantic positions")
    save(
        folder.parent / (folder.name + "_clean.json"),
        [
            {"render_id": task.data[k]["render_id"], "gold": task.data[k]["gold"], **v}
            for k, v in task.clean.items()
        ],
    )
    for i in range(0, len(task.keys), 32):
        keys = task.keys[i : i + 32]
        delta = task.delta(keys)
        dx = project(delta, state["trained"].to(delta.device))
        noise = random_shift(
            dx[:: len(queries)],
            torch.Generator(device=delta.device).manual_seed(state["seed"] + i),
        )
        shifts = {
            "full": delta,
            "trained": dx,
            "mean": project(delta, state["mean"].to(delta.device)),
            "reverse": -dx,
            "random": noise.repeat_interleave(len(queries), dim=0),
        }
        if "projected_large" in arms:
            shifts["projected_large"] = match_norm(dx, delta)
            shifts["full_small"] = match_norm(delta, dx)
        for name in arms:
            path = folder / f"{name}_{i:04d}.json"
            if path.exists():
                if [r["render_id"] for r in json.loads(path.read_text())] != [
                    task.data[k]["render_id"] for k in keys
                ]:
                    raise ValueError("Shard IDs changed")
                continue
            shift = shifts[name]
            logits = task.forward(keys, shift)
            batch = [task.data[k] for k in keys]
            records = []
            for key, r, p, norm in zip(
                keys,
                batch,
                score(batch, logits),
                shift.flatten(1).norm(dim=1).tolist(),
                strict=True,
            ):
                w, v, q = key
                d = task.matches[w]
                donor = task.data[d, not v, "observer"]
                cf = task.data[w, not v, q]["gold"]
                before = task.clean[key]
                j, k = r["codes"].index(cf), r["codes"].index(r["gold"])
                base = before["logits"]
                records.append(
                    {
                        **p,
                        "world_id": w,
                        "donor": d,
                        "render_id": r["render_id"],
                        "language": r["language"],
                        "query": q,
                        "visible": v,
                        "gold": r["gold"],
                        "cf_gold": cf,
                        "patch_norm": norm,
                        "clean": before["pred"],
                        "clean_logits": base,
                        "clean_probabilities": before["probabilities"],
                        "margin_shift": p["logits"][j]
                        - p["logits"][k]
                        - base[j]
                        + base[k],
                        "donor_copy": p["top"]
                        == donor["code_ids"][donor["codes"].index(donor["gold"])],
                        "donor_ok": all(
                            task.clean[d, b, "observer"]["correct"]
                            for b in (True, False)
                        ),
                    }
                )
            save(path, records)


def paraphrases(dev, lang):
    worlds, matches, _ = dev
    rows = [
        render(w, lang, "paraphrase", q, v)
        for w in worlds
        for v in (False, True)
        for q in QUERIES
    ]
    return worlds, matches, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--binding", action="store_true")
    parser.add_argument("--equalize", action="store_true")
    parser.add_argument("--protect-all", action="store_true")
    parser.add_argument("--paraphrase", action="store_true")
    parser.add_argument("--bases", type=Path)
    args = parser.parse_args()
    if args.equalize and (args.binding or args.protect_all or args.paraphrase):
        parser.error("Use --equalize with --bases alone")
    if args.binding and (args.protect_all or args.paraphrase):
        parser.error("Use --bases for the frozen binding condition")
    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = args.seed
    torch.manual_seed(seed)
    out = args.out
    manifest = {
        "config": cfg,
        "seed": seed,
        "source": model.source(cfg),
        "binding": args.binding,
        "equalize": args.equalize,
        "protect_all": args.protect_all,
        "paraphrase": args.paraphrase,
        "code": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
            if args.binding or p.name != "binding.py"
        },
    }
    if args.binding or args.equalize:
        from .binding import development_panel as binding_panel

        if not args.bases:
            parser.error("Frozen evaluation requires --bases")
        manifest["bases"] = {
            l: hashlib.sha256((args.bases / l / "basis.pt").read_bytes()).hexdigest()
            for l in cfg["languages"]
        }
    check_run(out, manifest, args.resume)
    if not (out / "environment.json").exists():
        preflight(out)
    tok = model.tokenizer(cfg)
    net = model.load(cfg)
    status = {
        "manifest": digest(manifest),
        "complete": {},
        "passed": None,
        "reason": "Development only, inspect per-query gates",
    }
    for lang in cfg["languages"]:
        folder = out / lang
        folder.mkdir(exist_ok=True)
        if args.binding or args.equalize:
            state = torch.load(
                args.bases / lang / "basis.pt", map_location="cpu", weights_only=True
            )
            if (
                state["config"] != cfg
                or state["seed"] != seed
                or state["language"] != lang
                or state["layer"] != LAYER
            ):
                raise ValueError("Incompatible fit")
            if args.equalize:
                if state["queries"] != QUERIES:
                    raise ValueError("Use all-control fit")
                dev = development_panel(seed)
                tasks = [("norm", paraphrases(dev, lang))]
                queries = QUERIES
                arms = ["projected_large", "full_small"]
            else:
                tasks = [(f"event{t}", binding_panel(seed, t)) for t in (1, 2)]
                queries = QUERIES[:2]
                arms = ["trained", "full", "random"]
        else:
            state = fit(net, tok, lang, seed, folder, cfg, args.protect_all)
            dev = development_panel(seed)
            tasks = [("eval", dev)]
            if args.paraphrase:
                tasks.append(("paraphrase", paraphrases(dev, lang)))
            queries = QUERIES
            arms = ["trained", "mean", "full", "random", "reverse"]
        for name, records in tasks:
            task = Assay(net, tok, records, lang, queries)
            save(folder / (name + "_worlds.json"), task.worlds)
            active = arms if name != "paraphrase" else ["trained", "full", "random"]
            evaluate(task, state, folder / name, active, queries)
            status["complete"][f"{lang}/{name}"] = {
                "worlds": len(task.worlds),
                "prompts": len(task.keys),
                "arms": active,
            }
            save(out / "status.json", status)
            print(lang, name, status["complete"][f"{lang}/{name}"], flush=True)


if __name__ == "__main__":
    main()
