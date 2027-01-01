"""Evaluation-only inputs pinned by revision and SHA256. No upstream code executed."""

import hashlib
import json
import random
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

PATH = Path("data/external")
TOM = "https://raw.githubusercontent.com/zhchen18/ToMBench/4f491f0784ed31ef93a8837615fbc48f885cf78d/"
BELE = "https://huggingface.co/datasets/facebook/belebele/resolve/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/"
LANGS = {
    "zh": "zho_Hans",
    "en": "eng_Latn",
    "sw": "swh_Latn",
    "ha": "hau_Latn",
    "yo": "yor_Latn",
}


def files():
    PATH.mkdir(exist_ok=True, parents=True)
    for line in Path("configs/external.sha256").read_text().splitlines():
        sha, name = line.split("  ", 1)
        file = PATH / name
        if not file.exists():
            if name == "LICENSE":
                url = TOM + name
            elif name.split(".")[0] in LANGS.values():
                url = BELE + name
            else:
                url = TOM + "data/" + quote(name)
            with urlopen(url, timeout=60) as response:
                raw = response.read()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"Unexpected download {name}")
            file.write_bytes(raw)
        if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed benchmark {name}")


def item(dataset, lang, index, group, task, story, question, options, gold):
    directive = (
        "请根据故事回答问题，只输出一个选项字母。"
        if lang == "zh" and dataset == "tom"
        else "Answer with one option letter only."
    )
    codes = list("ABCD")
    text = "\n".join(
        [
            directive,
            story,
            question,
            *[f"{k}: {o}" for k, o in zip(codes, options, strict=True)],
        ]
    )
    return {
        "render_id": f"{dataset}-{lang}-{index}",
        "language": lang,
        "world_id": str(group),
        "template": dataset,
        "query": task,
        "text": text,
        "codes": codes,
        "gold": gold,
        "spans": {},
        "prompt_checksum": hashlib.sha256(text.encode()).hexdigest(),
    }


def tom():
    for name in ("False Belief Task", "Percepts-Knowledge Links"):
        records = [
            json.loads(line)
            for line in (PATH / (name + ".jsonl")).read_text().splitlines()
        ]
        location = name.startswith("False")
        selected = (
            [r for r in records if "Location false beliefs" in r["能力\nABILITY"]]
            if location
            else records
        )
        if len(selected) != (300 if location else 40):
            raise ValueError(name)
        for i, r in enumerate(selected):
            if location and selected[i - i % 6]["故事"] != r["故事"]:
                raise ValueError("Unmatched story")
            task = (
                [
                    "current",
                    "initial",
                    "search_1",
                    "search_2",
                    "second_order_1",
                    "second_order_2",
                ][i % 6]
                if location
                else "percepts"
            )
            for lang in ("zh", "en"):
                story, q, prefix = (
                    ("故事", "问题", "选项")
                    if lang == "zh"
                    else ("STORY", "QUESTION", "OPTION-")
                )
                yield item(
                    "tom",
                    lang,
                    f"{name}-{i}",
                    f"{name}-{i // (6 if location else 2)}",
                    task,
                    r[story],
                    r[q],
                    [r[prefix + c] for c in "ABCD"],
                    r["答案\nANSWER"],
                )


def reading(seed):
    tables = {}
    for lang, code in LANGS.items():
        rows = map(json.loads, (PATH / (code + ".jsonl")).read_text().splitlines())
        tables[lang] = {(r["link"], r["question_number"]): r for r in rows}
    keys = sorted(tables["en"])
    if len(keys) != 900 or any(set(keys) != set(t) for t in tables.values()):
        raise ValueError("Unmatched questions")
    random.Random(seed).shuffle(keys)
    used = set()
    for gold in range(1, 5):
        count = 0
        for key in keys:
            if key[0] in used or int(tables["en"][key]["correct_answer_num"]) != gold:
                continue
            used.add(key[0])
            for lang, table in tables.items():
                r = table[key]
                if int(r["correct_answer_num"]) != gold:
                    raise ValueError("Unmatched answer")
                index = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
                yield item(
                    "belebele",
                    lang,
                    index,
                    index,
                    "reading",
                    r["flores_passage"],
                    r["question"],
                    [r[f"mc_answer{i}"] for i in range(1, 5)],
                    "ABCD"[gold - 1],
                )
            count += 1
            if count == 24:
                break
        if count != 24:
            raise ValueError("Insufficient unique passages")
