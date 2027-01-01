"""Exploratory English factorial local screen with a frozen one-witness basis.

Each receiver world fixes one focus role, one donor and a 32-row batch across
all five arms. Each paired contrast flips the focus person's access alone.
The donor carries a one-person cue. The site selection supplies the recipient
role, so a pass alone cannot show transfer of a bound donor role.
"""

import argparse
import hashlib
import json
import time
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments import (
    apertus,
    apertus_gain,
    proposal,
    role_panel,
)
from experiments import apertus_transfer as t
from shared_computation import cache
from shared_computation.cli import check_run, digest, preflight

RECIPIENT = Path("runs/role-panel-15t-v1")
SOURCE = Path("runs/transfer-15000")
PIN = {
    SOURCE
    / "manifest.json": "d9932002cc27ef8a75616c6e3967f549bbb4cdaf25dad34c35d351d1a13a9ec5",
    SOURCE
    / "coordinates.pt": "72057491a46478195f060d34907b09d90d9c400edcbeda079897252b18fc5a7c",
    SOURCE
    / "select-donors.pt": "1076ed4a9741d24ebc576b61d87decce8e981c8b1f66c6ce2fb0112f46b679c9",
    SOURCE
    / "select-en-donors.parquet": "cca4ea5fd00b297c00a71c4b31e2d5be1780d8cde9e6779861008fce989ae464",
    RECIPIENT
    / "manifest.json": "7ee7250384cb93c35ab71edc0a545285c5d6e44d1f2d376d8afaa484e2307410",
    RECIPIENT
    / "raw.parquet": "a7ec8f117ce2bd189dc8a5affc0968bd9c90893b7139376d8186873930d8a2a5",
}
ARMS = ("clean", "swap", "same", "random", "reverse")
CONTROLS = ("other", "mover", "physical")


def frozen():
    for path, sha in PIN.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unverified input {path}")
    meta = json.loads((SOURCE / "manifest.json").read_text())
    if meta["revision"] != apertus.REV or meta["block"] != t.BLOCK or t.BLOCK != 7:
        raise ValueError("Wrong checkpoint or block")
    axis = torch.load(SOURCE / "coordinates.pt", map_location="cpu", weights_only=True)[
        "axes"
    ]["en"]
    donors = torch.load(
        SOURCE / "select-donors.pt", map_location="cpu", weights_only=True
    )["en"]["en"]
    torch.testing.assert_close(axis.norm(dim=1), torch.ones(4))
    if donors.shape != (192, 4) or not torch.isfinite(donors).all():
        raise ValueError("Malformed donor values")
    raw = pd.read_parquet(SOURCE / "select-en-donors.parquet")
    expected = list(t.panel("en", "select_donor"))
    source_words = set()
    for r, s in zip(expected, raw.to_dict("records"), strict=True):
        if (
            any(
                s[k] != r[k]
                for k in (
                    "world_id",
                    "render_id",
                    "gold",
                    "text",
                    "visible",
                    "prompt_checksum",
                )
            )
            or list(s["codes"]) != r["codes"]
        ):
            raise ValueError("Mismatched donor order")
        source_words.update(s["text"].lower().replace(".", "").split())
        a = s["codes"].tolist().index(s["gold"])
        np.testing.assert_equal(s["margin"], s["logits"][a] - s["logits"][1 - a])
    receiver_words = role_panel.NAMES["en"].split()[4:] + [
        s.split()[-1] for s in proposal.OBJECTS["en"] + proposal.COLORS["en"]
    ]
    if source_words.intersection(w.lower() for w in receiver_words):
        raise ValueError("Overlapping names, objects or colors")
    valid = raw.margin.gt(0).to_numpy().reshape(96, 2).all(1)
    return axis, donors, valid


def focus_index(i):
    return ((i // 24) // 2 + (i // 2 % 4) // 2 + i % 2) % 2


def prepare(tok, valid):
    rows = [
        r
        for r in role_panel.prompts("dev")
        if r["language"] == "en" and r["wording"] in ("viewpoint", "control")
    ]
    proposal.encode(tok, rows)
    old = pd.read_parquet(RECIPIENT / "raw.parquet")
    old = old[
        (old.language == "en") & old.wording.isin(["viewpoint", "control"])
    ].reset_index(drop=True)
    if len(rows) != 3072 or old.render_id.duplicated().any():
        raise ValueError("Incomplete archived panel")
    links = np.random.default_rng(31).permutation(96)
    # Locate the end of the designated clause independently of query length.
    prefixes = []
    for r, s in zip(rows, old.to_dict("records"), strict=True):
        if (
            any(
                r[k] != s[k]
                for k in (
                    "render_id",
                    "prompt_checksum",
                    "story",
                    "text",
                    "gold",
                    "access",
                    "order",
                    "query",
                    "tokens",
                )
            )
            or list(s["code_ids"]) != r["code_ids"]
        ):
            raise ValueError("Historical prompt mismatch")
        i = int(r["world_id"][-3:])
        f = focus_index(i)
        focus = "AB"[f]
        name = role_panel.NAMES["en"].split()[r["roles"][f]]
        seen = bool(int(r["access"][f]))
        cue = proposal.CUES["en"][0][int(seen)]
        clause = f" {name} {cue} this move."
        end = r["story"].index(clause) + len(clause)
        last = r["order"][-1] == focus
        if (end == len(r["story"])) != last:
            raise ValueError("Misplaced target clause")
        prefixes.append(r["story"][:end])
        idx = int(links[i])
        q = r["query"]
        r.update(
            idx=idx,
            visible=seen,
            physical=r["destination"],
            focus=focus,
            last=last,
            other_seen=bool(int(r["access"][1 - f])),
            asked=q,
            query="target" if q == focus else "other" if q in "AB" else q,
            donor_id=f"simple-select_donor-{idx:03d}",
            donor_ok=bool(valid[idx]),
            clause_end=end,
        )
    ids = tok(prefixes, add_special_tokens=True).input_ids
    tails = {
        v: tok(f" {cue} this move.", add_special_tokens=False).input_ids
        for v, cue in enumerate(proposal.CUES["en"][0])
    }
    for r, h in zip(rows, ids, strict=True):
        tail = tails[int(r["visible"])]
        if len(tail) < 4 or h[-len(tail) :] != tail or r["ids"][: len(h)] != h:
            raise ValueError("Trailing tokens do not match the donor convention")
        r["position"] = len(h) - len(r["ids"]) - 1
        r["site_tokens"] = h[-4:]
    meta = pd.DataFrame(
        [
            {
                k: r[k]
                for k in (
                    "story_id",
                    "order",
                    "access",
                    "focus",
                    "asked",
                    "last",
                    "other_seen",
                    "donor_id",
                    "donor_ok",
                    "position",
                    "clause_end",
                    "site_tokens",
                )
            }
            for r in rows
        ]
    )
    old["query"] = [r["query"] for r in rows]
    old["idx"] = [r["idx"] for r in rows]
    old["visible"] = [r["visible"] for r in rows]
    old = old.drop(columns=list(set(old.columns) & set(meta.columns))).join(meta)
    if (
        len(old.groupby(["world_id", "idx"])) != 96
        or not old.groupby("idx").world_id.nunique().eq(1).all()
    ):
        raise ValueError("Repeated donor assignment")
    if (
        not old.groupby(["focus", "destination", "order", "access", "query"])
        .size()
        .eq(24)
        .all()
    ):
        raise ValueError("Unbalanced focus assignment")
    # Alignment and replay checks on every actual single-witness change.
    by_key = {(r["world_id"], r["order"], r["access"], r["query"]): r for r in rows}
    for r in rows:
        other = r["access"]
        f = "AB".index(r["focus"])
        flip = other[:f] + str(int(not r["visible"])) + other[f + 1 :]
        alt = by_key[r["world_id"], r["order"], flip, r["query"]]
        if (r["gold"] != alt["gold"]) != (r["query"] == "target") or r["idx"] != alt[
            "idx"
        ]:
            raise ValueError("Incorrect changed or unaffected set")
        r["cf_render_id"] = alt["render_id"]
    meta["cf_render_id"] = [r["cf_render_id"] for r in rows]
    return rows, meta, old


def trials(base, frame):
    if not frame.render_id.equals(base.render_id):
        raise ValueError("Clean/edit ordering mismatch")
    d = base.loc[
        base["query"] == "target",
        [
            "world_id",
            "story_id",
            "focus",
            "order",
            "visible",
            "last",
            "other_seen",
            "donor_ok",
            "idx",
        ],
    ].set_index("story_id")
    for q in ("target", *CONTROLS):
        x = base[base["query"] == q].set_index("story_id").loc[d.index]
        y = frame[frame["query"] == q].set_index("story_id").loc[d.index]
        d[q + "_clean"] = x.margin > 0
        d[q + "_stable"] = x.pred == y.pred
        d[q + "_correct"] = y.margin > 0
        if q == "target":
            d["eligible"] = d.donor_ok & d.target_clean
            d["win"] = y.margin < 0
            d["tie"] = y.margin == 0
            d["margin_shift"] = x.margin - y.margin
            d["outside"] = y.outside
    d["hits"] = d.eligible & d.win
    d["joint"] = d.hits & d.other_stable & d.mover_stable & d.physical_stable
    cells = d.groupby(["world_id", "order", "other_seen"])
    if not cells.visible.nunique().eq(2).all() or not cells.size().eq(2).all():
        raise ValueError("Incomplete visibility pairs")
    d["paired"] = cells.target_clean.transform("all")
    return d.reset_index()


def summarize(d):
    mask = d.eligible
    result = {
        "worlds": d.world_id.nunique(),
        "n": len(d),
        "pairs": len(d) // 2,
        "paired": int(d.paired.sum() // 2),
        "eligible": int(mask.sum()),
        "wins": int(d.hits.sum()),
        "ties": int((d.tie & mask).sum()),
        "joint": int(d.joint.sum()),
        "donor_pairs": d.loc[d.donor_ok, "idx"].nunique(),
        "all_hits": int(d.win.sum()),
        "paired_eligible": int((mask & d.paired).sum()),
        "paired_hits": int((d.hits & d.paired).sum()),
        "add_n": int((mask & ~d.visible).sum()),
        "remove_n": int((mask & d.visible).sum()),
        "add": int((d.hits & ~d.visible).sum()),
        "remove": int((d.hits & d.visible).sum()),
        "margin_shift": d.loc[mask, "margin_shift"].mean(),
        "outside": d.outside.mean(),
    }
    for q, suffix in product(("target", *CONTROLS), ("clean", "stable", "correct")):
        k = f"{q}_{suffix}"
        result[k] = int(d[k].sum())
    return result


def decide(groups):
    draws = np.random.default_rng(31).multinomial(96, [1 / 96] * 96, size=5000)

    def total(arm, key):
        return draws @ groups[arm].groupby("world_id")[key].sum().to_numpy()

    den = total("swap", "eligible")
    if not (den > 0).all():
        raise ValueError("Insufficient independent histories")
    rates = {k: total(k, "hits") / den for k in ARMS}
    limits = {}

    def interval(name, x):
        limits[name] = np.quantile(x, [0.025, 0.975]).tolist()

    interval("swap", rates["swap"])
    interval("joint", total("swap", "joint") / den)
    interval("sham", rates["swap"] - np.maximum(rates["reverse"], rates["random"]))
    for q in CONTROLS:
        interval(q, total("swap", q + "_stable") / 768)
    interval("same", total("same", "target_stable") / 768)
    x = summarize(groups["swap"])
    lead = x["wins"] - max(groups[k].hits.sum() for k in ("random", "reverse"))
    gate = {
        "competence": min(x["target_clean"], x["other_clean"], x["physical_clean"])
        >= 0.8 * x["n"]
        and x["paired"] >= 0.75 * x["pairs"],
        "strict": x["wins"] >= 0.7 * x["eligible"] and min(x["add"], x["remove"]) > 0,
        "controls": all(x[q + "_stable"] >= 0.9 * x["n"] for q in CONTROLS),
        "same": groups["same"].target_stable.mean() >= 0.9,
        "shams": lead >= 0.3 * x["eligible"] and limits["sham"][0] > 0,
    }
    return {
        "gates": {k: bool(v) for k, v in gate.items()},
        "point_pass": all(gate.values()),
        "intervals": limits,
    }


def validate(old):
    # Synthetic perfect replacement, null stability, and ties on the full design.
    perfect = old.copy()
    perfect["pred"] = perfect.gold
    perfect["margin"] = 1.0
    edit = perfect.copy()
    target = edit["query"] == "target"
    edit.loc[target, "pred"] = edit.loc[target, "gold"].map(
        {" red": " white", " white": " red"}
    )
    edit.loc[target, "margin"] = -1.0
    hit = trials(perfect, edit)
    same = trials(perfect, perfect)
    groups = {k: same for k in ARMS}
    groups["swap"] = hit
    if not decide(groups)["point_pass"] or hit.joint.sum() != hit.eligible.sum():
        raise ValueError("Failed positive control")
    edit.loc[target, "margin"] = 0.0
    groups["swap"] = trials(perfect, edit)
    if decide(groups)["point_pass"] or groups["swap"].hits.any():
        raise ValueError("Strict tie credited")
    print("Archived clean", summarize(trials(old, old)), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    tok = apertus.tokenizer()
    axis, donors, valid = frozen()
    rows, meta, old = prepare(tok, valid)
    validate(old)
    if args.validate:
        return
    if not args.out:
        parser.error("--out required for scoring")
    out = args.out
    manifest = {
        "revision": apertus.REV,
        "block": 7,
        "gain": 1,
        "seed": 31,
        "batch": 32,
        "frozen": {str(k): v for k, v in PIN.items()},
        "panel": digest(rows),
        "sources": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), Path(t.__file__), Path(role_panel.__file__))
        },
    }
    apertus.verify_snapshot()
    check_run(out, manifest, False)
    # Recheck after hashing the snapshot. Another job may have started.
    while torch.cuda.mem_get_info()[0] < 23 * 1024**3:
        time.sleep(5)
    preflight(out)
    cache.save(out / "panel.json", rows)
    net = apertus_gain.load_net()
    axis, donors = axis.to(net.device), donors.to(net.device)
    groups = {}
    summaries = []
    strata = []
    start = perf_counter()
    for arm in ARMS:
        frame = t.forward(net, tok, rows, axis, donors, arm).join(meta)
        requested = donors[
            2 * frame.idx.to_numpy()
            + ((frame.visible == (arm == "same")).astype(int)).to_numpy()
        ]
        np.testing.assert_array_equal(
            np.stack(frame.requested), requested.cpu().numpy()
        )
        if arm == "clean":
            base = frame
            link = {
                "n": len(base),
                "choices_changed": int((base.pred != old.pred).sum()),
                "strict_changed": int(((base.margin > 0) != (old.margin > 0)).sum()),
                "max_abs_margin_diff": float((base.margin - old.margin).abs().max()),
            }
            cache.save(out / "clean-link.json", link)
            print("Rebatched clean", link, flush=True)
        else:
            np.testing.assert_array_equal(np.stack(frame.before), np.stack(base.before))
        t.save_frame(frame, out / f"{arm}.parquet")
        d = trials(base, frame)
        groups[arm] = d
        summaries.append({"arm": arm, **summarize(d), "norm": frame.norm.mean()})
        for (focus, order, other), g in d.groupby(["focus", "order", "other_seen"]):
            strata.append(
                {
                    "arm": arm,
                    "focus": focus,
                    "order": order,
                    "other_seen": other,
                    "last": bool(g.iloc[0]["last"]),
                    **summarize(g),
                }
            )
        cache.atomic(out / "summary.csv", pd.DataFrame(summaries).to_csv(index=False))
        cache.atomic(out / "by-role.csv", pd.DataFrame(strata).to_csv(index=False))
        print(summaries[-1], flush=True)
    cache.save(
        out / "status.json",
        {
            "manifest": digest(manifest),
            "seconds": perf_counter() - start,
            "complete": True,
            "passed": None,
            "purpose": "Exploratory site-designated one-witness cue donation.",
            **decide(groups),
        },
    )


if __name__ == "__main__":
    main()
