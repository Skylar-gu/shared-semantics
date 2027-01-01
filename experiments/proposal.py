"""Balanced two-box pretraining pilot. Use python -m experiments.proposal."""

import argparse
import hashlib
import json
import shutil
from contextlib import ExitStack
from itertools import combinations, product
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from shared_computation import cache, model, pilot
from shared_computation.cli import check_run, digest, preflight
from shared_computation.language_screen import summarize
from shared_computation.score import score

NAMES = {
    "en": "Emma Paul Rosa Adam Maya Leo Anna Victor",
    "fr": "Emma Paul Rosa Adam Maya Léo Anna Victor",
    "zh": "小梅 小杰 小林 小芳 小云 小刚 小丽 小明",
}
OBJECTS = {
    "en": ["the key", "the coin", "the ring", "the watch"],
    "fr": ["la clé", "la pièce", "la bague", "la montre"],
    "zh": ["钥匙", "硬币", "戒指", "手表"],
}
COLORS = {"en": [" red", " white"], "fr": [" rouge", " blanche"], "zh": ["红", "白"]}
CUES = {
    "en": [("does not see", "sees"), ("misses", "witnesses")],
    "fr": [("ne voit pas", "voit"), ("n’assiste pas à", "assiste à")],
    "zh": [("没有看到", "看到了"), ("没看见", "看见了")],
}


def episodes():
    for split in ("fit", "dev"):
        start = 0 if split == "fit" else 4
        population = combinations(range(start, start + 4), 2)
        for i, (pair, obj, m, dst) in enumerate(
            product(population, range(4), range(2), range(2))
        ):
            for lang in ["en"] if split == "fit" else NAMES:
                names = [NAMES[lang].split()[j] for j in pair]
                a, b = names[1 - m], names[m]
                x, y = names if (i // 4 + i // 16) % 2 == 0 else names[::-1]
                item = OBJECTS[lang][obj]
                old, new = [COLORS[lang][k].strip() for k in (1 - dst, dst)]
                for form in (
                    ["explicit"] if split == "fit" else ["explicit", "paraphrase"]
                ):
                    for seen in [False, True]:
                        cue = CUES[lang][int(form == "paraphrase")][int(seen)]
                        if lang == "en":
                            text = f"{x} and {y} both know that {item} is in the {old} box. {b} moves {item} to the {new} box. {a} {cue} this move."
                        elif lang == "fr":
                            text = f"{x} et {y} savent que {item} est dans la boîte {old}. {b} déplace {item} dans la boîte {new}. {a} {cue} ce déplacement."
                        else:
                            text = f"{x}和{y}都知道{item}在{old}色盒子里。{b}把{item}移到了{new}色盒子里。{a}{cue}这次移动。"
                        wid = f"proposal-{split}-{i:03d}"
                        yield {
                            "split": split,
                            "language": lang,
                            "world_id": wid,
                            "agents": list(pair),
                            "mover": m,
                            "object": obj,
                            "physical": dst,
                            "observer": dst if seen else 1 - dst,
                            "visible": seen,
                            "text": text,
                            "template": form,
                            "render_id": f"{wid}-{lang}-{form}-{int(seen)}",
                        }


def prompts(stories):
    demos = {
        "en": "Iris and Omar both know that the stamp is in the blue box. Iris moves the stamp to the green box. Omar does not see this move. Omar thinks the stamp is in the blue box.\n\nIris and Omar both know that the stamp is in the blue box. Iris moves the stamp to the green box. Omar sees this move. Omar thinks the stamp is in the green box.\n\n",
        "fr": "Iris et Omar savent que le timbre est dans la boîte bleue. Iris déplace le timbre dans la boîte verte. Omar ne voit pas ce déplacement. Omar pense que le timbre est dans la boîte bleue.\n\nIris et Omar savent que le timbre est dans la boîte bleue. Iris déplace le timbre dans la boîte verte. Omar voit ce déplacement. Omar pense que le timbre est dans la boîte verte.\n\n",
        "zh": "小雨和小森都知道邮票在蓝色盒子里。小雨把邮票移到了绿色盒子里。小森没有看到这次移动。小森认为邮票在蓝色盒子里。\n\n小雨和小森都知道邮票在蓝色盒子里。小雨把邮票移到了绿色盒子里。小森看到了这次移动。小森认为邮票在绿色盒子里。\n\n",
    }
    for r in stories:
        if r["split"] != "dev":
            continue
        lang = r["language"]
        item = OBJECTS[lang][r["object"]]
        for q in ["observer", "mover", "physical"]:
            person = NAMES[lang].split()[
                r["agents"][r["mover"] if q == "mover" else 1 - r["mover"]]
            ]
            fact = q == "physical"
            if lang == "en":
                query = (
                    f" {item.capitalize()} is now in the"
                    if fact
                    else f" {person} thinks {item} is in the"
                )
            elif lang == "fr":
                query = (
                    f" {item.capitalize()} est maintenant dans la boîte"
                    if fact
                    else f" {person} pense que {item} est dans la boîte"
                )
            else:
                query = f"{item}现在在" if fact else f"{person}认为{item}在"
            for demo in [False, True] if r["template"] == "explicit" else [False]:
                text = (demos[lang] if demo else "") + r["text"] + query
                yield {
                    **r,
                    "text": text,
                    "query": q,
                    "template": "two" if demo else r["template"],
                    "codes": COLORS[lang],
                    "gold": COLORS[lang][
                        r["observer" if q == "observer" else "physical"]
                    ],
                    "render_id": r["render_id"] + f"-{q}-{int(demo)}",
                    "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
                }


def encode(tok, rows):
    data = tok([r["text"] for r in rows], add_special_tokens=True).input_ids
    choices = "codes" in rows[0]
    if choices:
        endings = tok(
            [r["text"] + c for r in rows for c in r["codes"]], add_special_tokens=True
        ).input_ids
    for i, (r, ids) in enumerate(zip(rows, data, strict=True)):
        if len(ids) > 512:
            raise ValueError("Too many tokens")
        if choices:
            alternatives = endings[2 * i : 2 * i + 2]
            if (
                any(x[:-1] != ids for x in alternatives)
                or alternatives[0][-1] == alternatives[1][-1]
            ):
                raise ValueError(f"Unmatched answer boundary {r['render_id']}")
            r["code_ids"] = [x[-1] for x in alternatives]
        r.update(ids=ids, tokens=len(ids))


def prepare(tok):
    stories = list(episodes())
    questions = list(prompts(stories))
    for rows in (stories, questions):
        if len({r["render_id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate prompt")
        for i in range(0, len(rows), 128):
            encode(tok, rows[i : i + 128])
    return stories, questions


def run(net, tok, rows, out, activation, bloom):
    folder = out / ("activations" if activation else "answers")
    folder.mkdir(exist_ok=True)
    layers = net.transformer.h if bloom else net.model.layers
    if (
        activation
        and shutil.disk_usage(out).free
        < 10**10 + len(rows) * len(layers) * net.config.hidden_size * 2
    ):
        raise RuntimeError("Insufficient cache space")
    i = 0
    tokens = 0
    records = []
    torch.cuda.reset_peak_memory_stats()
    start = pilot.clock()
    while i < len(rows):
        batch = rows[
            i : i
            + (
                2
                if i == 0
                else min(32, 5500 // max(r["tokens"] for r in rows[i : i + 32]))
            )
        ]
        path = folder / (f"{i:05}.pt" if activation else f"{i:05}.json")
        if not path.exists():
            features = []

            def gather(module, args, output, features=features):
                hidden = output[0] if isinstance(output, tuple) else output
                features.append(hidden[:, -1].clone())

            inputs = model.inputs(batch, tok, net.device)
            if bloom:
                inputs.pop("position_ids")
            with ExitStack() as stack:
                if activation:
                    for layer in layers:
                        stack.callback(layer.register_forward_hook(gather).remove)
                logits = net(**inputs, logits_to_keep=1).logits[:, -1]
            clean = [{k: v for k, v in r.items() if k != "ids"} for r in batch]
            if activation:
                if len(features) != len(layers):
                    raise ValueError("Incomplete feature capture")
                cache.atomic(
                    path,
                    {
                        "features": torch.stack(features, dim=1).to(
                            device="cpu", dtype=torch.bfloat16
                        ),
                        "layers": list(range(len(layers))),
                        "records": clean,
                    },
                )
            else:
                saved = [
                    {
                        **r,
                        **s,
                        "top_correct": s["top"]
                        == r["code_ids"][r["codes"].index(r["gold"])],
                    }
                    for r, s in zip(clean, score(batch, logits), strict=True)
                ]
                cache.save(path, saved)
            tokens += sum(r["tokens"] for r in batch)
            if i == 0:
                cache.save(folder / "first.profile", pilot.profile(start, tokens))
        saved = (
            torch.load(path, map_location="cpu", weights_only=True)["records"]
            if activation
            else json.loads(path.read_text())
        )
        if [r["render_id"] for r in saved] != [r["render_id"] for r in batch]:
            raise ValueError("Changed IDs")
        records.extend(saved)
        i += len(batch)
    result = {
        "prompts": len(rows),
        "max_tokens": max(r["tokens"] for r in rows),
        "profile": pilot.profile(start, tokens),
    }
    if not activation:
        table = summarize(records)
        cache.atomic(out / "behavior.csv", table.to_csv(index=False))
        result["screens"] = {}
        for (l, form), g in table.groupby(["language", "condition"]):
            q = g.set_index("query")
            result["screens"][l + "-" + form] = bool(
                q.loc["observer", "both"] >= 72
                and min(q.loc["observer", "correct"], q.loc["physical", "correct"])
                >= 154
            )
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", choices=["early", "apertus", "bloom"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    bloom = args.checkpoint == "bloom"
    if bloom:
        from experiments import stage_bloom as group
    elif args.checkpoint == "early":
        from experiments import stage_early as group
    else:
        from experiments import apertus as group
    tok = group.tokenizer()
    stories, questions = prepare(tok)
    print(len(stories), len(questions), max(x["tokens"] for x in questions), flush=True)
    if args.validate:
        return
    group.verify_snapshot()
    manifest = {
        "checkpoint": args.checkpoint,
        "model": group.REPO,
        "revision": group.REV,
        "stories": digest(stories),
        "questions": digest(questions),
        "dtype": "fp16" if bloom else "bf16",
        "backend": "eager" if bloom else "sdpa",
        "source": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(group.__file__),
                *Path(model.__file__).parent.glob("*.py"),
            ]
        },
    }
    check_run(args.out, manifest, args.resume)
    if not (args.out / "environment.json").exists():
        preflight(args.out)
        env = json.loads((args.out / "environment.json").read_text())
        env.update(dtype=manifest["dtype"], attention=manifest["backend"])
        cache.save(args.out / "environment.json", env)
    net = (
        AutoModelForCausalLM.from_pretrained(
            group.DEST,
            local_files_only=True,
            use_safetensors=True,
            trust_remote_code=False,
            dtype=torch.float16 if bloom else torch.bfloat16,
            device_map="cuda",
            attn_implementation=manifest["backend"],
        )
        .eval()
        .requires_grad_(False)
    )
    status = {
        "manifest": digest(manifest),
        "passed": None,
        "reason": "Developmental feasibility only. Two color completions and independent English probes.",
    }
    for name, panel in [("behavior", questions), ("activations", stories)]:
        status[name] = run(net, tok, panel, args.out, name == "activations", bloom)
        cache.save(args.out / "status.json", status)
        print(name, status[name], flush=True)


if __name__ == "__main__":
    main()
