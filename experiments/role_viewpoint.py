"""Exploratory test of regular viewpoint completions on fixed role histories."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM

from experiments import apertus, proposal
from experiments import role_panel as rp
from shared_computation import cache
from shared_computation.cli import check_run, digest, preflight

FORMS = ("view", "knowledge")
STEMS = {
    "en": (
        " In {name}’s view, {item} is in the",
        " As far as {name} knows, {item} is in the",
    ),
    "fr": (
        " D’après {name}, {item} est dans la boîte",
        " D’après ce que sait {name}, {item} est dans la boîte",
    ),
    "zh": ("从{name}的角度来看，{item}在", "据{name}所知，{item}在"),
}


LITERAL = ("perspective", "opinion")
OTHER = {
    "en": (
        " From {name}’s point of view, {item} is in the",
        " In {name}’s opinion, {item} is in the",
    ),
    "fr": (
        " Du point de vue {of_name}, {item} est dans la boîte",
        " De l’avis {of_name}, {item} est dans la boîte",
    ),
    "zh": ("从{name}的视角看，{item}在", "依{name}看，{item}在"),
}


def prompts(split, literal=False):
    stems, forms = (OTHER, LITERAL) if literal else (STEMS, FORMS)
    for row in rp.prompts(split):
        if row["query"] in ("A", "B"):
            lang = row["language"]
            who = rp.NAMES[lang].split()[row["roles"]["AB".index(row["query"])]]
            idx = rp.WORDINGS.index(row["wording"])
            of_name = ("d’" if who[0] in "AEIOU" else "de ") + who
            prompt = stems[lang][idx].format(
                of_name=of_name, name=who, item=proposal.OBJECTS[lang][row["object"]]
            )
            row["wording"] = forms[idx]
            row["text"] = row["story"] + prompt
            row["prompt_checksum"] = hashlib.sha256(row["text"].encode()).hexdigest()
            row["render_id"] = f"{row['story_id']}-{forms[idx]}-{row['query']}"
        yield row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--literal", action="store_true")
    args = parser.parse_args()
    forms = LITERAL if args.literal else FORMS
    tok = apertus.tokenizer()
    rows = rp.prepare(tok, "dev", renderer=lambda split: prompts(split, args.literal))
    print(len(rows), max(r["tokens"] for r in rows), digest(rows), flush=True)
    if args.validate:
        return
    snapshot = rp.verify_snapshot(apertus.DEST, apertus.REV)
    manifest = {
        "prompts": digest(rows),
        "snapshot": snapshot,
        "batch": 48,
        "split": "dev",
        "worlds": digest(list(rp.worlds("dev"))),
        "forms": list(forms),
        "scripts": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(rp.__file__), Path(proposal.__file__))
        },
    }
    out = args.out
    check_run(out, manifest, False)
    preflight(out)
    start = perf_counter()
    net = (
        AutoModelForCausalLM.from_pretrained(
            apertus.DEST,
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
    raw = rp.run(net, tok, rows, out)
    raw.to_parquet(out / "raw.parquet", index=False)
    tables = rp.summarize(raw, forms)
    for k, frame in tables.items():
        frame.to_csv(out / f"{k}.csv", index=False)
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "complete": True,
            "passed": None,
            "prompts": len(raw),
            "seconds": perf_counter() - start,
            "peak": torch.cuda.max_memory_allocated(),
        },
    )
    print(
        tables["qualification"][
            ["language", "task", "wording", "A_both", "B_both", "point_pass"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
