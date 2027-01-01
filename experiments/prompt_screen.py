"""Fixed prompt confirmation and separate post-review discovery panel."""

import argparse
import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

from shared_computation import model
from shared_computation.cache import save
from shared_computation.cli import check_run, digest, preflight
from shared_computation.language_screen import behavior
from shared_computation.prompt_panel import record
from shared_computation.splits import build_split

LANGS = ("en", "fr", "zh", "sw", "ha", "yo")


def signature(w):
    return digest(
        {k: w[k] for k in ("agents", "objects", "locations", "initial", "variants")}
    )


def development(seed):
    previous = {
        signature(w) for s in (30, 73) if s < seed for w in build_split(s, "dev")
    }
    return [
        w
        for w in build_split(seed, "dev")
        if len(w["variants"]["0"]["events"]) == 1 and signature(w) not in previous
    ]


def panel(discovery, historical=False):
    worlds = development(74 if discovery else 73)
    arms = ["original", "reminder" if historical else "local"]
    if discovery:
        arms += ["letter", "word", "fewshot", "reverse"]
    for i, world in enumerate(worlds):
        for query in ("observer", "physical"):
            demos = examples(i, query) if discovery else ()
            for lang in LANGS:
                for arm in arms:
                    ex = (
                        demos
                        if arm == "fewshot"
                        else demos[::-1]
                        if arm == "reverse"
                        else ()
                    )
                    for v in (False, True):
                        r = record(world, lang, query, v, "fewshot" if ex else arm, ex)
                        r.update(template=arm, render_id=r["render_id"] + "-" + arm)
                        yield r


MONOLINGUAL_CHAT = """<|im_start|>user
{{ messages[0]['content'] }}<|im_end|>
<|im_start|>assistant
{{ '' }}"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--historical-english", action="store_true")
    mode.add_argument("--discovery", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    rows = list(panel(args.discovery, args.historical_english))
    tok = model.tokenizer(cfg)
    if not args.historical_english:
        tok.chat_template = MONOLINGUAL_CHAT
        for lang in LANGS:
            text = next(r["text"] for r in rows if r["language"] == lang)
            actual = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            assert (
                actual
                == "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
            )
    manifest = {
        "chat_template": tok.chat_template,
        "seed": 74 if args.discovery else 73,
        "config": cfg,
        "model": model.source(cfg),
        "rows": digest(rows),
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), *Path(model.__file__).parent.glob("*.py")]
        },
    }
    check_run(args.out, manifest, args.resume)
    preflight(args.out)
    result = behavior(
        model.load(cfg),
        tok,
        rows,
        "screen",
        args.out,
        token_limit=2048 if args.discovery else 512,
    )
    save(args.out / "status.json", result)


def examples(i, query):
    return demo_bank()[query, i % 6]


@lru_cache
def demo_bank():
    fit = [w for w in build_split(30, "fit") if len(w["variants"]["0"]["events"]) == 1]
    bank = {}
    for q in ("observer", "physical"):
        for i in range(6):
            codes = ("ABC", "DEF")[i % 2]
            pair = []
            for v in (False, True):
                letter = codes[(i // 2 + int(v)) % 3]
                w = next(
                    w
                    for w in fit
                    if w["codes"] == list(codes)
                    and all(w != a for a, _ in pair)
                    and record(w, "en", q, v, "original")["gold"] == letter
                )
                pair.append((w, v))
            bank[q, i] = pair
    return bank


if __name__ == "__main__":
    main()
