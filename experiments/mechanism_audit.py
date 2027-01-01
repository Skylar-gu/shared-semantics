"""Read-only CPU checks on the mechanism, behavior and Kiswahili runs."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from shared_computation.splits import build_split

ROOT = Path("runs/mechanism")
BEHAVIOR = Path("runs/behavior-followup")
TARGET = Path("runs/target-kiswahili")
LANGS = ("en", "fr", "zh")


def read(path):
    return json.loads(path.read_text())


def records(folder, pattern="*.json"):
    return [r for p in sorted(folder.glob(pattern)) for r in read(p)]


def prediction(r, arm):
    cell = r[arm]
    pred = r["codes"][int(np.argmax(cell["logits"]))]
    assert pred == cell["pred"]
    return pred


def factorial(lang):
    path = ROOT / "factorial" / lang
    rows = records(path, "batch_*.json")
    prompts = {r["render_id"]: r for r in read(path / "prompts.json")}
    worlds = {w["world_id"]: w for w in build_split(30, "dev")}
    summary = read(ROOT / "factorial/summary.json")[lang]
    groups = defaultdict(list)
    totals = Counter()
    assert len(prompts) == 384 and len(rows) == 192
    for r in rows:
        key, seen, q = r["world_id"], r["visible"], r["query"]
        w = worlds[key]
        (move,) = w["variants"]["0"]["events"]
        initial = w["initial"][move["object"]]
        other = w["initial"][1 - move["object"]]
        old = move["destination"]
        new = 3 - initial - old
        p = prompts[r["render_id"]]
        assert p["prompt_checksum"] == r["prompt_checksum"]
        mapping = p["code_to_index"]
        predictions = {}
        for arm in ("zero", "visibility", "destination", "joint", "random"):
            pred = prediction({**r["outcomes"], "codes": r["codes"]}, arm)
            predictions[arm] = mapping[pred]
        assert np.isclose(
            r["outcomes"]["joint"]["patch_norm"], r["outcomes"]["random"]["patch_norm"]
        )
        assert r["outcomes"]["zero"]["pred"] == r["natural"]["zero"]
        gold = {}
        for a in ("zero", "visibility", "destination", "joint"):
            vis = seen ^ (a in ("visibility", "joint"))
            loc = new if a in ("destination", "joint") else old
            gold[a] = (
                other
                if q == "unrelated"
                else initial
                if q == "observer" and not vis
                else loc
            )
            assert mapping[r["oracle"][a]] == gold[a]
            if gold[a] != gold["zero"]:
                totals[a, "changed"] += 1
                totals[a, "hit"] += predictions[a] == gold[a]
                totals[a, "noise"] += predictions["random"] == gold[a]
            totals[q, a, int(seen)] += predictions[a] == gold[a]
        visible = ("zero", "destination") if seen else ("visibility", "joint")
        missed = ("visibility", "joint") if seen else ("zero", "destination")
        for label, (left, right) in zip(
            ("seen_flips", "missed_flips"), (visible, missed), strict=True
        ):
            totals[q, label] += predictions[left] != predictions[right]
        ok = all(gold[a] == predictions[a] for a in gold)
        totals[q, "all_four_correct"] += ok
        groups[key, seen].append((ok, r["oracle"] == r["natural"]))
        if q == "observer" and not seen:
            totals["unseen-to-seen joint", predictions["joint"] == old] += 1
    assert len(groups) == 48 and all(len(g) == 4 for g in groups.values())
    assert (
        sum(all(a for a, b in g) for g in groups.values())
        == summary["all_four_all_queries"]
    )
    for q, g in summary["interaction"].items():
        for metric in ("seen_flips", "missed_flips", "all_four_correct"):
            assert totals[q, metric] == g[metric]
        for a in ("visibility", "destination", "joint"):
            for v in (0, 1):
                assert totals[q, a, v] == summary[a][f"{q}_{v}"]["hits"]
    print(
        lang,
        "changed / hits / noise",
        [
            [totals[a, b] for b in ("changed", "hit", "noise")]
            for a in ("visibility", "destination", "joint")
        ],
    )
    print(
        "observer V,D,J missed / seen",
        [
            [totals["observer", a, v] for v in (0, 1)]
            for a in ("visibility", "destination", "joint")
        ],
    )
    print(
        "D physical, mover",
        [
            sum(totals[q, "destination", v] for v in (0, 1))
            for q in ("physical", "mover")
        ],
    )
    print("joint old instead of new", totals["unseen-to-seen joint", True])


def probes():
    from relational import panels

    table = pd.DataFrame(panels(30))
    shards = [
        torch.load(p, weights_only=True, map_location="cpu")
        for p in sorted((ROOT / "relational").glob("*.pt"))
    ]
    saved = [r for s in shards for r in s["records"]]
    metrics = pd.read_parquet(ROOT / "relational-metrics.parquet")
    assert len(table) == len(saved) == 2304 and table.render_id.is_unique
    for r, s in zip(table.to_dict("records"), saved, strict=True):
        assert (
            r["prompt_checksum"] == s["prompt_checksum"]
            and r["render_id"] == s["render_id"]
        )
        assert r["query_seen"] == (
            r["final_seen"] if r["queried_event"] == 2 else 1 - r["final_seen"]
        )
        assert r["seen_object"] == (
            r["final_object"] if r["final_seen"] else 1 - r["final_object"]
        )
        assert r["gold"] == r["codes"][r["choice_order"].index(r["belief"])]
        assert s["correct"] == (
            r["gold"] == prediction({**r, "unpatched": s}, "unpatched")
        )
    table["correct"] = [r["correct"] for r in saved]
    mono = table[
        (table.language == table.query_language) & (table.template == "explicit")
    ]
    english = mono[(mono.split == "fit") & (mono.language == "en")]
    assert len(english) == 192
    # Fresh closed-form binary ridge solves in float64 using 192 training rows.
    # All three targets are balanced, so the two class weights are both one.
    features = torch.cat([s["features"] for s in shards])
    for layer, site, label in [
        (20, "event_end", "final_seen"),
        (20, "event_end", "seen_object"),
        (44, "final", "query_seen"),
    ]:
        i = shards[0]["layers"].index(layer)
        j = shards[0]["sites"].index(site)
        x = features[:, i, j].double().numpy()
        if site == "event_end":
            x = x.reshape(-1, 4, x.shape[1])[:, [0, 1, 0, 1]].reshape(x.shape)
        x -= x[english.index].mean(0)
        t = x[english.index]
        gram = x @ t.T / np.sum(t**2, axis=1).mean()
        signed = english[label].to_numpy() * 2 - 1
        assert signed.sum() == 0
        pred = (
            gram @ np.linalg.solve(gram[english.index] + 0.1 * np.eye(len(t)), signed)
            > 0
        )
        for lang in LANGS:
            dev = mono[(mono.language == lang) & (mono.split == "dev")]
            ok = pred[dev.index] == dev[label].to_numpy()
            match = metrics[
                (metrics.source == "en")
                & (metrics.target == lang)
                & (metrics.query_language == lang)
                & (metrics.template == "explicit")
                & (metrics.label == label)
                & (metrics.layer == layer)
                & (metrics.site == site)
                & (metrics.method == "activation")
            ]
            assert len(match) == 1 and np.isclose(
                ok.mean(), match.iloc[0].balanced_accuracy
            )
            assert np.isclose(
                ok.reshape(-1, 2).all(1).mean(), match.iloc[0].both_correct
            )
            print(
                lang,
                label,
                "decoded, pairs, behavior pairs",
                ok.sum(),
                ok.reshape(-1, 2).all(1).sum(),
                dev.correct.to_numpy().reshape(-1, 2).all(1).sum(),
            )


def behavioral():
    for path in (BEHAVIOR / "diagnosis", BEHAVIOR / "kiswahili", TARGET / "target"):
        rows = records(path)
        assert len({r["render_id"] for r in rows}) == len(rows)
        saved = pd.read_csv(path.with_suffix(".csv"))
        for r in rows:
            assert r["correct"] == (prediction({**r, "clean": r}, "clean") == r["gold"])
        df = pd.DataFrame(rows)
        for g in saved.itertuples():
            group = df[
                (df.language == g.language)
                & (df.template == g.condition)
                & (df["query"] == g.query)
            ]
            keys = (
                ["world_id", "other_visible"]
                if path.name == "diagnosis"
                else ["world_id"]
            )
            s = group.groupby(keys).correct
            assert s.size().eq(2).all() and s.all().sum() == g.both
            assert group.correct.sum() == g.correct and len(group) == g.n
    rows = records(TARGET / "repair")
    original = {
        r["prompt_checksum"]: r["pred"] for r in records(BEHAVIOR / "kiswahili")
    }
    assert len({r["render_id"] for r in rows}) == 384
    summary = read(TARGET / "repair-summary.json")
    norms = {
        (r["world_id"], r["visible"]): r["matched"]["token_norms"]
        for r in rows
        if r["query"] == "observer"
    }
    for q in ("observer", "physical"):
        group = [r for r in rows if r["query"] == q]
        print(
            q,
            "baseline disagreement",
            sum(
                original[r["prompt_checksum"]] != prediction(r, "baseline")
                for r in group
            ),
        )
        for arm in ("identity", "matched", "random", "opposite"):
            gains = losses = eligible = rescued = correct = 0
            pairs = Counter()
            for r in group:
                assert np.allclose(
                    norms[r["world_id"], r["visible"]], r["random"]["token_norms"]
                )
                base = prediction(r, "baseline") == r["gold"]
                trial = prediction(r, arm) == r["gold"]
                selected = not base and prediction(r, "reference") == r["gold"]
                gains += trial and not base
                losses += base and not trial
                eligible += selected
                rescued += selected and trial
                correct += trial
                pairs[r["world_id"]] += trial
            counts = [correct, eligible, rescued, gains, losses]
            check = summary[q][arm]
            assert counts == [
                check["all"][k]
                for k in (
                    "correct",
                    "eligible",
                    "rescued",
                    "wrong_to_right",
                    "right_to_wrong",
                )
            ]
            assert sum(x == 2 for x in pairs.values()) == check["both"]
            print(arm, counts, check["both"])
        # One bootstrap draw contains each sampled world's two visibility states.
        gaps = defaultdict(int)
        for r in group:
            gaps[r["world_id"]] += int(r["matched"]["correct"]) - int(
                r["random"]["correct"]
            )
        sample = np.random.default_rng(30).choice(list(gaps.values()), (5000, 96))
        print(
            q,
            "matched minus noise",
            sum(gaps.values()) / 192,
            np.quantile(sample.mean(1) / 2, [0.025, 0.975]),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for language in LANGS:
            factorial(language)
        behavioral()
        probes()
