"""Development-only controlled Mandarin cue and location contrasts."""

from copy import deepcopy
from hashlib import sha256
from itertools import product

from .binding import _adapt, _row
from .clause import development_panel
from .render import render
from .splits import build_split
from .world import answers, replay

OPAQUE = (
    "盒子都不透明。放东西时，谁也看不到盒子里原有的东西。两人没有交流过物品的位置。\n"
)
QUERIES = ["observer", "physical", "mover", "unrelated"]


def edit(row, condition):
    """Update Unicode spans after changing observation cues or question text."""
    text = row["text"]
    spans = deepcopy(row["spans"])
    if not condition.startswith("original"):
        for name in sorted(
            [k for k in spans if k.endswith(".visibility")], reverse=True
        ):
            a, b = spans[name]
            cue = {"看到了": "看见了", "没有看到": "没看见"}[text[a:b]]
            text = text[:a] + cue + text[b:]
            for k, (i, j) in list(spans.items()):
                if (i, j) == (a, b):
                    spans[k] = [a, a + len(cue)]
                elif i >= b:
                    spans[k] = [i + len(cue) - (b - a), j + len(cue) - (b - a)]
    if condition == "opaque":
        text = OPAQUE + text
        spans = {k: [a + len(OPAQUE), b + len(OPAQUE)] for k, (a, b) in spans.items()}
    if condition in ("think", "search"):
        agent = text[slice(*spans["query.agent"])]
        obj = text[slice(*spans["query.item"])]
        question = f"{agent}认为{obj}在哪个盒子里？"
        if question not in text:
            raise ValueError("Unexpected belief question")
        if condition == "think":
            text = text.replace(question, question.replace("认为", "觉得"))
        else:
            new = f"{agent}会先去哪个盒子里找{obj}？"
            text = text.replace(question, new)
            start = text.index(new) + new.index(obj)
            spans["query.item"] = [start, start + len(obj)]
    if condition.endswith("echo"):
        text = text.replace("看到最后一次移动了吗？", "有没有看到最后一次移动？")
        text = text.replace(": 是", ": 看到了").replace(": 否", ": 没看到")
    return {
        **row,
        "text": text,
        "spans": spans,
        "template": condition,
        "render_id": row["render_id"] + "-" + condition,
        "prompt_checksum": sha256(text.encode()).hexdigest(),
    }


def single(seed):
    worlds, matches, _ = development_panel(seed)
    rows = []
    for w, v, q in product(worlds, [False, True], [*QUERIES, "visibility", "actor"]):
        r = render(w, "zh", "explicit", q, v)
        for condition in ["original", "equal", "opaque"]:
            rows.append(edit(r, condition))
        if q == "visibility":
            for condition in ["original_echo", "equal_echo"]:
                rows.append(edit(r, condition))
    return worlds, matches, rows


def histories(seed):
    dev = [
        w for w in build_split(seed, "dev") if len(w["variants"]["0"]["events"]) == 2
    ]
    for i, base in enumerate(dev[::2]):
        # Use the same lexical identities in a matched layout pair.
        for together in (False, True):
            w = deepcopy(base)
            w["world_id"] = f"layout-{i:02}-{int(together)}"
            w["layout_pair"] = i
            w["together"] = together
            w["changed_event"] = 1 + (i // 4) % 2
            w["codes"] = list("GHI" if (i // 2) % 2 == 0 else "JKL")
            yield w


def two(seed):
    for w in histories(seed):
        spare = 3 - sum(w["initial"])
        for t, other in product((1, 2), (False, True)):
            h = _adapt(w, t, not other if t == 1 else other)
            h["codes"] = w["codes"]
            for v, variant in h["variants"].items():
                events = variant["events"]
                for index, e in enumerate(events, 1):
                    e["destination"] = (
                        w["initial"][1 - e["object"]]
                        if not w["together"] and index == w["changed_event"]
                        else spare
                    )
                states = replay(w["initial"], events)
                variant.update(
                    states=states,
                    answers={
                        **answers(states, [events[t - 1]]),
                        "visibility": int(v == "0"),
                    },
                )
            for visible in (False, True):
                row = _row(h, "zh", visible, "observer")
                for condition in ["original", "equal", "think", "opaque", "search"]:
                    r = edit(row, condition)
                    r.update(
                        other_visible=other,
                        layout_pair=w["layout_pair"],
                        together=w["together"],
                        changed_event=w["changed_event"],
                        render_id=r["render_id"] + f"-{int(other)}",
                    )
                    yield r
