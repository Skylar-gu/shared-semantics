"""One-move behavioral screen at the final Apertus 8B pretraining checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

REPO = "swiss-ai/Apertus-8B-2509"
REV = "96982d7c559fab9c2b19b6934ad28499c5c341e9"
CARD_REV = "3162c99675aa588097cecd4a24b9aa1f712af477"
DEST = Path("/dev/shm/shared-semantics-apertus-15t")
FILES = {
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    *(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5)),
}


def stage():
    from experiments.download_nemo import stage as fetch

    fetch(REPO, REV, DEST, FILES, license_revision=CARD_REV)


CUE = {"en": "Answer:", "fr": "Réponse :", "zh": "答案："}
DEMO = {
    "en": (
        "Iris and Omar both know that the stamp is in the silver box. "
        "Iris moves the stamp to the gold box. Omar {cue} this move.\n"
        "Where does Omar think the stamp is?\n"
        "G: the gold box   H: the silver box   I: the copper box"
    ),
    "fr": (
        "Iris et Omar savent tous les deux que le timbre est dans la boîte argentée. "
        "Iris déplace le timbre dans la boîte dorée. Omar {cue} ce déplacement.\n"
        "Selon Omar, où se trouve le timbre ?\n"
        "G: la boîte dorée   H: la boîte argentée   I: la boîte cuivrée"
    ),
    "zh": (
        "小雨和小森都知道邮票在银色盒子里。小雨把邮票移到了金色盒子里。小森{cue}这次移动。\n"
        "小森认为邮票在哪个盒子里？\nG: 金色盒子   H: 银色盒子   I: 铜色盒子"
    ),
}
# score.encode applies the tokenizer template before it verifies all completions.
# A base model gets one BOS and the exact prompt, with no chat-control tokens.
BASE_TEMPLATE = "{{ bos_token }}{{ messages[0]['content'] }}"


def demonstrations(language):
    from shared_computation.render import VISIBILITY

    examples = []
    for cue, gold in zip(VISIBILITY["explicit"][language], "HG", strict=True):
        story = DEMO[language].format(cue=cue)
        examples.append(f"{story}\n{CUE[language]} {gold}\n\n")
    return "".join(examples)


def panel():
    from shared_computation.generate import LANGUAGES, worlds
    from shared_computation.render import render

    for w in worlds(30, split="pilot"):
        for lang in LANGUAGES:
            for condition, prefix in [("zero", ""), ("two", demonstrations(lang))]:
                for visible in (False, True):
                    for query in ("observer", "physical"):
                        r = render(w, lang, "explicit", query, visible)
                        text = prefix + r["text"] + "\n" + CUE[lang]
                        offset = len(prefix)
                        yield {
                            **r,
                            "template": condition,
                            "render_id": f"{r['render_id']}-{condition}",
                            "text": text,
                            "spans": {
                                k: [a + offset, b + offset]
                                for k, (a, b) in r["spans"].items()
                            },
                            "prompt_checksum": hashlib.sha256(
                                text.encode()
                            ).hexdigest(),
                            "codes": [" " + c for c in r["codes"]],
                            "gold": " " + r["gold"],
                            "code_to_index": {
                                " " + c: j for c, j in r["code_to_index"].items()
                            },
                        }


def tokenizer():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        DEST, local_files_only=True, use_fast=True, padding_side="left"
    )
    if not tok.is_fast or tok.bos_token_id != 1 or tok.pad_token_id != 3:
        raise ValueError("Unexpected tokenizer special tokens")
    tok.chat_template = BASE_TEMPLATE
    return tok


def verify_snapshot():
    from experiments.download_nemo import verify

    meta = json.loads((DEST / "snapshot.json").read_text())
    if (
        meta["repo"],
        meta["revision"],
        meta["license_revision"],
        set(meta["files"]),
    ) != (REPO, REV, CARD_REV, FILES):
        raise ValueError("Unexpected snapshot")
    for name, entry in meta["files"].items():
        verify(DEST / name, entry)
    return meta


def validate(tok):
    from itertools import batched

    from shared_computation.score import encode

    codes = {}
    lengths = []
    for batch in batched(panel(), 64):
        encode(batch, tok, 512)
        default = tok([r["text"] for r in batch]).input_ids
        for r, expected in zip(batch, default, strict=True):
            if r["ids"] != expected:
                raise ValueError(
                    "Base completion prompt differs from tokenizer defaults"
                )
            lengths.append(len(expected))
            for c, i in zip(r["codes"], r["code_ids"], strict=True):
                if codes.setdefault(c, i) != i or tok.decode([i]) != c:
                    raise ValueError("Unexpected continuation")
    if len(lengths) != 2304 or len(set(codes.values())) != 6:
        raise ValueError("Unexpected pilot panel or answer tokens")
    return {
        "count": len(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "codes": codes,
    }


def gates(table):
    outcomes = {}
    for (condition, lang), records in table.groupby(["condition", "language"]):
        q = records.set_index("query")
        if (
            set(q.index) != {"physical", "observer"}
            or len(q) != 2
            or not (q.n == 192).all()
            or not (q.pairs == 96).all()
        ):
            raise ValueError("Incomplete paired evaluation")
        outcomes[f"{condition}-{lang}"] = bool(
            q.loc["observer", "both"] >= 72 and (q.correct >= 154).all()
        )
    if len(outcomes) != 6:
        raise ValueError("Missing pilot conditions")
    return outcomes


def run(net, tok, out, resume=False):
    import pandas as pd

    from shared_computation import generate
    from shared_computation.cache import atomic, save
    from shared_computation.cli import check_run, digest, preflight
    from shared_computation.language_screen import behavior

    if net.config.model_type != "apertus" or tok.chat_template != BASE_TEMPLATE:
        raise ValueError("Expected the Apertus base completion setup")
    out = Path(out)
    rows = list(panel())
    manifest = {
        "snapshot": json.loads((DEST / "snapshot.json").read_text()),
        "seed": 30,
        "dtype": "bf16",
        "attention": "sdpa",
        "prompt_template": BASE_TEMPLATE,
        "prompts": digest(rows),
        "count": len(rows),
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(__file__).with_name("download_nemo.py"),
                *Path(generate.__file__).parent.glob("*.py"),
            ]
        },
    }
    check_run(out, manifest, resume)
    if not (out / "environment.json").exists():
        preflight(out)
    if (out / "status.json").exists():
        return json.loads((out / "status.json").read_text())
    atomic(
        out / "renders.jsonl",
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
    )
    summary = behavior(net, tok, rows, "behavior", out)
    table = pd.read_csv(out / "behavior.csv")
    outcome = gates(table)
    result = {
        "manifest": digest(manifest),
        "behavior": summary,
        "pilot_worlds": 96,
        "changed_pairs_per_cell": {"observer": 96, "physical": 0},
        "passed_by_condition": outcome,
        "passed": all(outcome[f"zero-{lang}"] for lang in generate.LANGUAGES),
        "reason": "Primary zero-shot behavioral screen only. Two demonstrations are a sensitivity check. No causal or developmental inference.",
    }
    save(out / "status.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("stage", "validate", "run"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "stage":
        stage()
        return
    if args.action == "run" and not args.out:
        parser.error("--out required for run")
    verify_snapshot()
    tok = tokenizer()
    if args.action == "validate":
        print(json.dumps(validate(tok), indent=2))
        return
    import torch
    from transformers import AutoModelForCausalLM

    net = (
        AutoModelForCausalLM.from_pretrained(
            DEST,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda",
        )
        .eval()
        .requires_grad_(False)
    )
    print(run(net, tok, args.out, args.resume))


if __name__ == "__main__":
    main()
