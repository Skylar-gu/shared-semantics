"""Recount the system-free foreign-only Qwen pilot without project imports."""

import argparse
import hashlib
import json
import os
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

LANGS = ("en", "fr", "zh")
QUESTIONS = ("observer", "unrelated", "physical", "mover")
ARMS = ("opposite", "same", "random", "reverse")
LOCAL = ("identity", "fixed")


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_panel(folder, manifest, tok, side, lang):
    name = f"{side}-{lang}"
    panel = json.loads((folder / f"{name}-panel.json").read_text())
    require(digest(panel) == manifest["panels"][name], "Panel hash changed")
    worlds, matches, rows = panel
    n = 64 if side == "fit" else 96
    ids = [r["world_id"] for r in worlds]
    qs = QUESTIONS if side == "recipient" else ("observer",)
    keys = list(product(ids, (False, True), qs))
    require(
        len(ids) == len(set(ids)) == n
        and set(ids) == set(matches)
        and len(rows) == len(keys),
        "Incomplete world panel",
    )
    meta = {w["world_id"]: w for w in worlds}
    scores = json.loads((folder / f"{name}-clean.json").read_text())
    seen = {}
    for key, r, c in zip(keys, rows, scores, strict=True):
        wid, v, q = key
        w = meta[wid]
        for x in (r, c):
            require(
                (x["world_id"], x["visible"], x["query"]) == key, "Wrong row ordering"
            )
        require(
            r["render_id"] == c["render_id"] and r["language"] == lang,
            "Changed prompts",
        )
        wrapper = (
            "<|im_start|>user\n" + r["text"] + "<|im_end|>\n<|im_start|>assistant\n"
        )
        require(
            tok.decode(r["ids"], clean_up_tokenization_spaces=False) == wrapper
            and "<|im_" not in r["text"],
            "Foreign system or other message",
        )
        require(
            hashlib.sha256(r["text"].encode()).hexdigest() == r["prompt_checksum"],
            "Checksum mismatch",
        )
        if side == "fit":
            require(
                w["split"] == "fit" and wid.startswith("fit-30-"),
                "Unapproved fit world",
            )
        else:
            require(
                w["split"] == "dev"
                and wid.startswith(f"pictured-dev-{manifest['seed']}-{side}-"),
                "Unexpected dev world",
            )
            (ev,) = w["variants"][str(int(v))]["events"]
            o = ev["object"]
            require(
                ev["visible"] == v and ev["destination"] != w["initial"][o],
                "Bad intervention",
            )
            expected = ev["destination"]
            if q == "unrelated":
                expected = w["initial"][1 - o]
            elif q == "observer" and not v:
                expected = w["initial"][o]
            require(
                c["gold"] == r["gold"] == w["codes"][w["choice_order"].index(expected)],
                "Incorrect oracle",
            )
        require(c["codes"] == r["codes"] == w["codes"], "Changed codebook")
        logits = np.asarray(c["logits"])
        j = c["codes"].index(c["gold"])
        require(
            c["margin"] == logits[j] - np.delete(logits, j).max()
            and c["pred"] == r["codes"][logits.argmax()],
            "Bad clean result",
        )
        seen[key] = (r, c)
    return worlds, matches, seen


def verify_axes(folder, target):
    x = torch.load(folder / f"{target}-axes.pt", weights_only=True, map_location="cpu")
    others = set(LANGS) - {target}
    projected = x["projected"]
    require(
        set(x["sources"]) == others and x["recipient"] == target,
        "Wrong fitted languages",
    )
    require(
        set(projected)
        == {f"fit-{l}" for l in others}
        | {f"{k}-{l}" for l in LANGS for k in ("donor", "recipient")},
        "Recipient fit leaked",
    )
    means = []
    for l in sorted(others):
        values = projected["fit-" + l]
        require(values.shape == (64, 2, 4), "Invalid fit size")
        means.append((values[:, 1] - values[:, 0]).mean(0))
    torch.testing.assert_close(
        x["fixed"], torch.stack(means).mean(0), atol=2e-4, rtol=2e-5
    )
    torch.testing.assert_close(x["lines"].norm(dim=-1), torch.ones(4))
    return x


def audit(folder, tok):
    status = json.loads((folder / "status.json").read_text())
    config = json.loads((folder / "manifest.json").read_text())
    expected = {
        (s, t, a)
        for s, t in product(LANGS, repeat=2)
        for a in (*ARMS, *(LOCAL if s == t else ()))
    }
    require(
        status["complete"]
        and status["manifest"] == digest(config)
        and config["layer"] == 20
        and config["gain"] == 1,
        "Run mismatch",
    )
    require(
        status["finished"] == config["plan"]
        and {tuple(x) for x in status["finished"]} == expected,
        "Incomplete arms",
    )
    panels = {
        (s, l): verify_panel(folder, config, tok, s, l)
        for s, l in product(("fit", "recipient", "donor"), LANGS)
    }
    for side in ("recipient", "donor"):
        for l in ("fr", "zh"):
            require(
                panels[side, l][:2] == panels[side, "en"][:2], "Mismatched translations"
            )
    receivers, links, _ = panels["recipient", "en"]
    donors, reverse, _ = panels["donor", "en"]
    wd = {w["world_id"]: i for i, w in enumerate(donors)}
    wr = {w["world_id"]: i for i, w in enumerate(receivers)}
    require(
        set(wr).isdisjoint(wd) and {v: k for k, v in links.items()} == reverse,
        "Donors not one-to-one",
    )
    for r in receivers:
        d = donors[wd[links[r["world_id"]]]]
        require(
            all(
                set(r[k]).isdisjoint(d[k])
                for k in ("agents", "objects", "locations", "codes")
            ),
            "Copy risk",
        )
        a, b = [w["variants"]["0"]["events"][0] for w in (r, d)]
        require(
            (a["mover"], a["object"]) == (b["mover"], b["object"]),
            "Unmatched donor roles",
        )
    axes = {l: verify_axes(folder, l) for l in LANGS}
    table = pd.read_parquet(folder / "interventions.parquet")
    groups = table.groupby(["source", "target", "arm"])
    summaries = pd.read_csv(folder / "summary.csv").set_index(
        ["source", "target", "arm"]
    )
    require(
        set(groups.groups) == expected
        and len(summaries) == 54
        and not summaries.index.has_duplicates,
        "Incomplete summary",
    )
    results = {}
    for (s, t, a), g in groups:
        rows = panels["recipient", t][2]
        donor = panels["donor", s][2]
        projections = axes[t]["projected"]
        values = []
        require(len(g) == 768, "Incomplete prompt rows")
        for r, (k, (item, c)) in zip(g.itertuples(), rows.items(), strict=True):
            wid, v, q = k
            d = links[wid]
            dv = v if a == "same" else not v
            source = donor[d, dv, "observer"][0]
            target = rows[wid, not v, q][0]["gold"]
            require(
                (r.render_id, r.prompt_checksum, r.gold, r.cf_gold, r.donor)
                == (
                    item["render_id"],
                    item["prompt_checksum"],
                    item["gold"],
                    target,
                    d,
                ),
                "Wrong edit target",
            )
            require(
                r.clean == c["pred"]
                and np.array_equal(r.clean_logits, c["logits"])
                and r.clean_margin == c["margin"],
                "Changed clean score",
            )
            require(
                r.donor_ok
                == all(donor[d, b, "observer"][1]["margin"] > 0 for b in (True, False)),
                "Wrong donor mask",
            )
            if a in ARMS:
                require(r.donor_visible == dv, "Reversed donor")
                shift = (
                    projections[f"donor-{s}"][wd[d], int(dv)]
                    - projections[f"recipient-{t}"][wr[wid], int(v)]
                )
                norm = float(shift.norm())
            elif a == "fixed":
                norm = float(axes[t]["fixed"].norm())
            else:
                norm = 0.0
                require(
                    np.array_equal(r.clean_logits, r.logits), "No-op changed choices"
                )
            require(
                abs(r.patch_norm - norm) < 1e-3 + 1e-5 * norm,
                "Projection length mismatch",
            )
            pred = item["codes"][r.logits.argmax()]
            require(r.pred == pred, "Wrong forced choice")
            j = item["codes"].index(target)
            margin = r.logits[j] - np.delete(r.logits, j).max()
            copy = r.top == source["code_ids"][source["codes"].index(source["gold"])]
            values.append(
                (
                    margin > 0,
                    margin == 0,
                    pred == c["pred"],
                    copy,
                    c["margin"] > 0,
                    r.donor_ok,
                )
            )
        results[s, t, a] = np.array(values).reshape(96, 2, 4, 6)
    for (s, t, a), summary in summaries.iterrows():
        arm = results[t if a in LOCAL else s, t, a]
        local = results[t, t, "opposite"]
        foreign = results[s, t, "opposite"]
        eligible = local[:, :, 0, 4] & local[:, :, 0, 5] & foreign[:, :, 0, 5]
        paired = eligible & local[:, :, 0, 4].all(1)[:, None]
        won = arm[:, :, 0, 0]
        keep = arm[:, :, 1:, 2].all(2)
        counts = {
            "eligible": eligible.sum(),
            "pair_eligible": paired.sum(),
            "wins": (eligible & won).sum(),
            "pair_wins": (paired & won).sum(),
            "all_wins": won.sum(),
            "joint": (eligible & won & keep).sum(),
            "all_joint": (won & keep).sum(),
            "local": (eligible & local[:, :, 0, 0]).sum(),
            "ties": (eligible & arm[:, :, 0, 1]).sum(),
            "donor_copy": arm[:, :, 0, 3].sum(),
            "clean_pairs": local[:, :, 0, 4].all(1).sum(),
            "clusters": eligible.any(1).sum(),
        }
        for i, q in enumerate(QUESTIONS):
            counts[q + "_stable"] = arm[:, :, i, 2].sum()
        for field, n in counts.items():
            require(n == summary[field], f"{s}/{t}/{a} wrong {field}")
    print(
        f"Verified {len(table)} intervention rows and {len(summaries)} conditional summaries over 96 one-to-one pairs."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--tokenizer",
        default=os.getenv("QWEN_PATH", "/root/models/Qwen2.5-14B-Instruct"),
    )
    args = parser.parse_args()
    audit(
        args.folder,
        AutoTokenizer.from_pretrained(
            args.tokenizer, local_files_only=True, use_fast=True
        ),
    )
