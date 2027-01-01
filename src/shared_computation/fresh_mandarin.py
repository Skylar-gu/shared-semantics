"""A fresh development vocabulary for the frozen gain replication."""

import hashlib
from itertools import product

from . import holdout
from .selective import QUERIES

GAIN = 1.4209741353988647
NAMES = [
    "小芸",
    "小鹏",
    "小蕾",
    "小斌",
    "小娜",
    "小宇",
    "小岚",
    "小俊",
    "小萍",
    "小东",
    "小雪",
    "小刚",
    "小宁",
    "小诚",
    "小琴",
    "小毅",
]
ITEMS = [
    "手表",
    "皮带",
    "橡皮",
    "口琴",
    "牙刷",
    "发夹",
    "硬币",
    "积木",
    "毛巾",
    "胶带",
    "钥匙",
    "纸船",
    "勺子",
    "书签",
    "头绳",
    "眼镜",
]


def render(w, q, v):
    row = holdout.render(w, "zh", q, v)
    text = row["text"]
    replacements = {
        **dict(zip(holdout.NAMES["zh"], NAMES, strict=True)),
        **dict(zip(holdout.ITEMS["zh"], ITEMS, strict=True)),
    }
    pieces = []
    last = 0
    for field, (a, b) in sorted(row["spans"].items(), key=lambda kv: kv[1]):
        if last > a:
            raise ValueError("Overlapping spans")
        pieces.append(text[last:a])
        start = sum(map(len, pieces))
        piece = replacements.get(text[a:b], text[a:b])
        pieces.append(piece)
        row["spans"][field] = [start, start + len(piece)]
        last = b
    updated = "".join(pieces) + text[last:]
    row.update(
        text=updated, prompt_checksum=hashlib.sha256(updated.encode()).hexdigest()
    )
    return row


def panels():
    for bank, old in [(NAMES, holdout.NAMES["zh"]), (ITEMS, holdout.ITEMS["zh"])]:
        if len(set(bank)) != 16 or set(bank) & set(old):
            raise ValueError("Repeated vocabulary")
    pools, links = holdout.panel(147)
    return {
        side: (
            worlds,
            links if side == "recipient" else {d: r for r, d in links.items()},
            [
                render(w, q, v)
                for w, v, q in product(
                    worlds,
                    (False, True),
                    QUERIES if side == "recipient" else ["observer"],
                )
            ],
        )
        for side, worlds in pools.items()
    }
