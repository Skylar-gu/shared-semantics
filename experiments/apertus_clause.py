"""One-witness positive control. Frozen, monolingual, one direction per trailing token."""

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
import torch.nn.functional as F

from experiments import apertus, apertus_gain, part2, proposal, proposal_exchange
from shared_computation import cache, model
from shared_computation.cli import check_run, digest, preflight
from shared_computation.score import score

GAINS = (0.5, 1, 1.5, 2)


def donors(lang):
    for i in range(16):
        for v in [False, True]:
            text = proposal_exchange.donor_text(lang, i, v)
            a = "Iris" if i % 2 else "Omar"
            if lang == "en":
                item = ("the stamp", "the book", "the pen", "the ball")[i // 2 % 4]
                prompt = f" {a} thinks {item} is in the"
                colors = [" blue", " green"]
            else:
                item = ("le timbre", "le livre", "le stylo", "le ballon")[i // 2 % 4]
                prompt = f" {a} pense que {item} est dans la boîte"
                colors = [" bleue", " verte"]
            dst = i // 8
            yield {
                "idx": i,
                "visible": v,
                "story": text,
                "text": text + prompt,
                "codes": colors,
                "gold": colors[dst if v else 1 - dst],
                "render_id": f"donor-{lang}-{i}-{int(v)}",
            }


def prepare(tok, lang):
    src = [
        s
        for s in proposal.episodes()
        if s["language"] == lang and s["split"] == "dev" and s["template"] == "explicit"
    ]
    fit = []
    names = proposal.NAMES[lang].split()
    for s in src:
        text = s["text"]
        for a, b in zip(names[4:], names[:4], strict=True):
            text = text.replace(a, b)
        fit.append({"text": text, "visible": s["visible"]})
    if lang == "en":
        assert [f["text"] for f in fit] == [
            s["text"] for s in proposal.episodes() if s["split"] == "fit"
        ]
    donor = list(donors(lang))
    questions = [q for q in proposal.prompts(src) if q["template"] == "explicit"]
    by_id = {s["render_id"]: s["text"] for s in src}
    for q in questions:
        q["story"] = by_id[q["render_id"].rsplit("-", 2)[0]]
        q["idx"] = int(q["world_id"][-3:]) % 16
        q["split"] = "check" if int(q["world_id"][-3:]) // 16 % 2 else "select"
    for rows in [fit, donor, questions]:
        proposal.encode(tok, rows)
        for r in rows:
            text = r.get("story", r["text"])
            ids = tok(text, add_special_tokens=True).input_ids
            cue = proposal.CUES[lang][0][r["visible"]]
            suffix = " " + cue + (" this move." if lang == "en" else " ce déplacement.")
            expected = tok(suffix, add_special_tokens=False).input_ids
            if (
                len(expected) < 4
                or ids[-len(expected) :] != expected
                or r["ids"][: len(ids)] != ids
            ):
                raise ValueError(f"Unmatched edit site {text}")
            r["position"] = len(ids) - len(r["ids"]) - 1
    return fit, donor, questions


def indices(batch, device):
    end = torch.tensor([r["position"] for r in batch], device=device)
    return torch.arange(len(batch), device=device)[:, None], end[
        :, None
    ] + torch.arange(-3, 1, device=device)


def capture(net, tok, rows):
    data = []
    scores = []
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        idx = indices(batch, net.device)
        fs = []

        def collect(module, args, output, idx=idx, fs=fs):
            h = output[0] if isinstance(output, tuple) else output
            fs.append(h[idx].float())

        with ExitStack() as stack:
            for layer in part2.LAYERS:
                stack.callback(
                    net.model.layers[layer].register_forward_hook(collect).remove
                )
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        data.append(torch.stack(fs, dim=1))
        if "gold" in batch[0]:
            scores.extend(score(batch, logits))
    return torch.cat(data), scores


def evaluate(net, tok, rows, axis, proj, arm, gain, layer):
    logs = []
    random = torch.randn(axis.shape, generator=torch.Generator().manual_seed(30)).to(
        net.device
    )
    random = F.normalize(random - (random * axis).sum(-1, keepdim=True) * axis, dim=-1)
    for i in range(0, len(rows), 32):
        batch = rows[i : i + 32]
        idx = indices(batch, net.device)
        donors = [2 * r["idx"] + int(r["visible"] == (arm == "same")) for r in batch]
        values = proj[donors]
        norms = []

        def hook(module, args, output, idx=idx, values=values, norms=norms):
            h = output[0] if isinstance(output, tuple) else output
            old = h[idx].float()
            delta = values - (old * axis).sum(-1)
            direction = random if arm == "random" else axis
            shifted = (
                old
                + (-gain if arm == "reverse" else gain) * delta[:, :, None] * direction
            )
            h[idx] = shifted.to(h.dtype)
            norms.extend((h[idx].float() - old).flatten(1).norm(dim=1).tolist())

        with net.model.layers[layer].register_forward_hook(hook):
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        for r, s, norm in zip(batch, score(batch, logits), norms, strict=True):
            logs.append(
                {
                    **{
                        k: r[k]
                        for k in (
                            "world_id",
                            "render_id",
                            "language",
                            "query",
                            "gold",
                            "visible",
                            "split",
                            "idx",
                            "prompt_checksum",
                        )
                    },
                    **s,
                    "gain": gain,
                    "layer": layer,
                    "arm": arm,
                    "norm": norm,
                }
            )
    return pd.DataFrame(logs)


def stats(base, changed, donor_ok):
    if not base.render_id.equals(changed.render_id):
        raise ValueError("Mismatch")

    def wide(t, name):
        return t.pivot(
            index=["world_id", "visible"], columns="query", values=name
        ).sort_index()

    clean = wide(base, "correct")
    eligible = clean.observer.groupby(level=0).transform("all")
    strict = (wide(base, "margin").observer > 0).groupby(level=0).transform("all")
    valid = wide(base, "idx").observer.map(donor_ok) & clean.observer
    margins = wide(changed, "margin").observer
    stable = wide(changed, "pred") == wide(base, "pred")
    win = margins < 0
    joint = win & stable.mover & stable.physical
    seen = win.index.get_level_values("visible")
    row = changed.iloc[0]
    return {
        "language": row.language,
        "split": row.split,
        "layer": int(row.layer),
        "gain": float(row.gain),
        "arm": row.arm,
        "eligible": int(eligible.sum()),
        "wins": int((win & eligible).sum()),
        "joint": int((joint & eligible).sum()),
        "add": int((win & eligible & ~seen).sum()),
        "remove": int((win & eligible & seen).sum()),
        "ties": int(((margins == 0) & eligible).sum()),
        "n": len(win),
        "mover": int(stable.mover.sum()),
        "physical": int(stable.physical.sum()),
        "unchanged": int(stable.observer.sum()),
        "strict_clean": int(strict.sum()),
        "strict_wins": int((win & strict).sum()),
        "donor_valid": int(valid.sum()),
        "donor_wins": int((win & valid).sum()),
        "all_wins": int(win.sum()),
        "shift": float((wide(base, "margin").observer - margins)[eligible].mean()),
    }


def passes(r):
    return (
        r["eligible"] > 0
        and r["wins"] >= 0.7 * r["eligible"]
        and min(r["mover"], r["physical"]) >= 0.9 * r["n"]
    )


def choose(records):
    best = max(records, key=lambda r: (r["joint"], -r["layer"]))
    return best["layer"]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    tok = apertus.tokenizer()
    panels = {lang: prepare(tok, lang) for lang in ("en", "fr")}
    if args.validate:
        print("Token checks passed")
        return
    out = args.out
    manifest = {
        "revision": apertus.REV,
        "layers": part2.LAYERS,
        "gains": list(GAINS),
        "panels": digest(panels),
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                Path(__file__),
                Path(apertus_gain.__file__),
                Path(proposal.__file__),
                Path(proposal_exchange.__file__),
                Path(part2.__file__),
            )
        },
    }
    check_run(out, manifest, args.resume)
    if not (out / "environment.json").exists():
        preflight(out)
    apertus.verify_snapshot()
    net = apertus_gain.load_net()
    start = perf_counter()
    results = []
    decision = {}
    for lang, (fit, donors_, questions) in panels.items():
        x, _ = capture(net, tok, fit)
        axis = F.normalize((x[1::2] - x[::2]).mean(0), dim=-1)
        donor, scores = capture(net, tok, donors_)
        proj = (donor * axis).sum(-1)
        cache.atomic(
            out / f"{lang}-basis.pt", {"axis": axis.cpu(), "donor": proj.cpu()}
        )
        cache.save(
            out / f"{lang}-donors.json",
            [{**r, **s} for r, s in zip(donors_, scores, strict=True)],
        )
        ok = {
            i: scores[2 * i]["correct"] and scores[2 * i + 1]["correct"]
            for i in range(16)
        }

        def get(
            split,
            arm,
            gain,
            layer,
            lang=lang,
            axis=axis,
            proj=proj,
            questions=questions,
        ):
            path = out / f"{lang}-{split}-{arm}-{gain}-{layer}.parquet"
            if not path.exists():
                i = part2.LAYERS.index(layer)
                frame = evaluate(
                    net,
                    tok,
                    [q for q in questions if q["split"] == split],
                    axis[i],
                    proj[:, i],
                    arm,
                    gain,
                    layer,
                )
                frame.to_parquet(path.with_suffix(".tmp"), index=False)
                path.with_suffix(".tmp").replace(path)
            return pd.read_parquet(path)

        base = get("select", "clean", 0, 15)
        local = []
        for layer in part2.LAYERS:
            trial = stats(base, get("select", "swap", 1, layer), ok)
            if layer == 31 and trial["shift"] != 0:
                raise ValueError("Last layer effect")
            local.append(trial)
        layer = choose(local)
        for gain in GAINS:
            if gain != 1:
                local.append(stats(base, get("select", "swap", gain, layer), ok))
        candidates = [r for r in local if r["layer"] == layer]
        winner = max(
            candidates,
            key=lambda r: (passes(r), r["joint"], -abs(r["gain"] - 1), -r["gain"]),
        )
        gain = winner["gain"]
        base = get("check", "clean", 0, 15)
        checks = {
            a: stats(base, get("check", a, gain, layer), ok)
            for a in ("swap", "random", "reverse", "same")
        }
        results.extend([*local, *checks.values()])
        if gain != 1:
            results.append(stats(base, get("check", "swap", 1, layer), ok))
        edit = checks["swap"]
        passed = (
            passes(winner)
            and passes(edit)
            and min(edit["wins"] - checks[a]["wins"] for a in ("random", "reverse"))
            >= 0.30 * edit["eligible"]
            and checks["same"]["unchanged"] >= 0.9 * edit["n"]
        )
        decision[lang] = {
            "layer": layer,
            "gain": gain,
            "donor_pairs": sum(ok.values()),
            "passed_recipient_screen": passed,
        }
        print(lang, decision[lang], flush=True)
        cache.atomic(out / "clause.csv", pd.DataFrame(results).to_csv(index=False))
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "selected": decision,
            "passed": None,
            "purpose": "exploratory one-witness control",
            "peak": torch.cuda.max_memory_allocated(),
            "seconds": perf_counter() - start,
        },
    )


if __name__ == "__main__":
    main()
