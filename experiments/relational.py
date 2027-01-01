"""Two-event descriptive decoders. Use run() for extraction, this CLI for CPU fits."""

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from shared_computation import cache, model, pilot, probes
from shared_computation.render import render
from shared_computation.score import encode, score
from shared_computation.splits import build_split
from shared_computation.world import answers, replay

LAYERS = [4, 10, 16, 20, 24, 30, 36, 44]
SITES = ["event_end", "final"]
LABELS = (
    "final_seen",
    "final_object",
    "seen_object",
    "query_agent",
    "query_object",
    "queried_event",
    "query_seen",
    "last",
    "physical",
    "belief",
)
FORMATS = [(l, l, "explicit") for l in probes.LANGUAGES]
DEV_FORMATS = (
    FORMATS
    + [(l, l, "paraphrase") for l in probes.LANGUAGES]
    + [("en", "fr", "explicit"), ("fr", "zh", "explicit"), ("zh", "en", "explicit")]
)


def _worlds(seed, split):
    if split not in ("fit", "dev"):
        raise ValueError("Only fit and dev")
    base = [
        w for w in build_split(seed, split) if len(w["variants"]["0"]["events"]) == 2
    ][:48]
    rng = random.Random(f"relational/{seed}/{split}")
    # Cross mover, object order and both possible destinations per object.
    schedules = {}
    for mover in (0, 1):
        schedule = [
            (obj, d0, d1) for obj in range(2) for d0 in range(2) for d1 in range(2)
        ] * 3
        rng.shuffle(schedule)
        schedules[mover] = schedule
    for w in base:
        mover = w["variants"]["0"]["events"][-1]["mover"]
        first, d0, d1 = schedules[mover].pop()
        dst = [
            [d for d in range(3) if d != start][k]
            for start, k in zip(w["initial"], [d0, d1], strict=True)
        ]
        variants = {}
        for seen in (False, True):
            seq = [
                {"mover": mover, "object": o, "destination": dst[o], "visible": v}
                for o, v in [(first, not seen), (1 - first, seen)]
            ]
            history = replay(w["initial"], seq)
            variants[str(int(seen))] = {
                "events": seq,
                "states": history,
                "answers": answers(history, seq),
            }
        yield {
            **w,
            "base_world_id": w["world_id"],
            "world_id": w["world_id"] + "-rel",
            "variants": variants,
        }
    if any(schedules.values()):
        raise ValueError("Unbalanced mover schedule")


def panels(seed=30):
    rows = []
    for split in ("fit", "dev"):
        for w in _worlds(seed, split):
            for lang, qlang, template in FORMATS if split == "fit" else DEV_FORMATS:
                for index, query in enumerate(("unrelated", "observer"), 1):
                    for seen in (False, True):
                        # With a common mover, the object unrelated to event 2 is
                        # exactly the event 1 object. Keep both full moves in view.
                        row = render(w, lang, template, query, seen, qlang)
                        v = w["variants"][str(int(seen))]
                        events, state = v["events"], v["states"][-1]
                        a, o = row["query_agent"], row["query_object"]
                        row.update(
                            split=split,
                            base_world_id=w["base_world_id"],
                            final_seen=int(seen),
                            final_object=events[1]["object"],
                            seen_object=events[int(seen)]["object"],
                            queried_event=index,
                            query_seen=int(events[index - 1]["visible"]),
                            last=state["last"][a][o],
                            physical=state["W"][o],
                            belief=state["B"][a][o],
                        )
                        rows.append(row)
    return rows


def _batches(rows):
    # All four versions of each story stay together after a two-prompt first batch.
    yield rows[:2]
    yield rows[2:4]
    for i in range(4, len(rows), 24):
        yield rows[i : i + 24]


def _read(path, batch):
    shard = torch.load(path, map_location="cpu", weights_only=True)
    records, x = shard["records"], shard["features"]
    if (
        shard["layers"] != LAYERS
        or shard["sites"] != SITES
        or x.shape[:3] != (len(batch), len(LAYERS), len(SITES))
        or x.dtype != torch.bfloat16
        or [(r["render_id"], r["prompt_checksum"]) for r in records]
        != [(r["render_id"], r["prompt_checksum"]) for r in batch]
    ):
        raise ValueError(f"Unmatched relational shard {path}")
    return records, x


@torch.no_grad()
def run(net, tok, out, seed=30):
    out = Path(out)
    folder = out / "relational"
    folder.mkdir(parents=True, exist_ok=True)
    rows = panels(seed)
    budget = len(rows) * len(LAYERS) * len(SITES) * net.config.hidden_size * 2
    if budget > 690_000_000 or shutil.disk_usage(out).free < 10**10 + budget:
        raise RuntimeError("Insufficient relational feature budget or disk space")
    for i in range(0, len(rows), 128):
        encode(rows[i : i + 128], tok, 512)
    # Both questions must present identical causal inputs through event 2.
    for i in range(0, len(rows), 4):
        for r, s in zip(rows[i : i + 2], rows[i + 2 : i + 4], strict=True):
            if (
                r["ids"][: r["positions"]["event_end"] + 1]
                != s["ids"][: s["positions"]["event_end"] + 1]
            ):
                raise ValueError("Question changes pre-query prefix")
    torch.cuda.reset_peak_memory_stats()
    start, tokens = pilot.clock(), 0
    for i, batch in enumerate(_batches(rows)):
        path = folder / f"{i:04d}.pt"
        if path.exists():
            _read(path, batch)
            continue
        with cache.capture(net, batch, LAYERS, SITES) as vectors:
            logits = net(
                **model.inputs(batch, tok, net.device), logits_to_keep=1
            ).logits[:, -1]
        x = torch.stack(vectors, dim=1).to(device="cpu", dtype=torch.bfloat16)
        records = []
        for r, s in zip(batch, score(batch, logits), strict=True):
            records.append(
                {
                    **s,
                    **{
                        k: r[k]
                        for k in (
                            "render_id",
                            "prompt_checksum",
                            "tokens",
                            "positions",
                            "code_ids",
                        )
                    },
                    "top_correct": s["top"]
                    == r["code_ids"][r["codes"].index(r["gold"])],
                }
            )
            tokens += r["tokens"]
        cache.atomic(
            path, {"layers": LAYERS, "sites": SITES, "records": records, "features": x}
        )
        if i == 0:
            cache.save(folder / "first.profile", pilot.profile(start, tokens))
    status = {
        "prompts": len(rows),
        "seed": seed,
        "layers": LAYERS,
        "sites": SITES,
        "profile": pilot.profile(start, tokens),
        "max_tokens": max(r["tokens"] for r in rows),
        "bytes": sum(f.stat().st_size for f in folder.glob("*.pt")),
    }
    cache.save(out / "relational-status.json", status)
    return status


def load(out, seed):
    status = json.loads((out / "relational-status.json").read_text())
    rows = panels(seed)
    if status["seed"] != seed or status["prompts"] != len(rows):
        raise ValueError("Unexpected seed or count")
    records, vectors = [], []
    for i, batch in enumerate(_batches(rows)):
        saved, x = _read(out / "relational" / f"{i:04d}.pt", batch)
        vectors.append(x)
        records.extend({**r, **s} for r, s in zip(batch, saved, strict=True))
    return pd.DataFrame(records), torch.cat(vectors)


GROUP = ["language", "query_language", "template"]


def behavior(table):
    results = []
    for key, g in table.groupby(["split", *GROUP]):
        for index in (0, 1, 2):
            sub = g if index == 0 else g[g.queried_event == index]
            pair = sub.pivot(
                index=["world_id", "queried_event"],
                columns="query_seen",
                values=["correct", "gold"],
            )
            if pair.isna().any().any() or (pair.gold[0] == pair.gold[1]).any():
                raise ValueError("Expected complete changed pairs")
            results.append(
                dict(
                    zip(["split", *GROUP], key, strict=True),
                    queried_event=index,
                    n=len(sub),
                    pairs=len(pair),
                    correct=int(sub.correct.sum()),
                    seen=int(pair.correct[1].sum()),
                    unseen=int(pair.correct[0].sum()),
                    both=int(pair.correct.all(axis=1).sum()),
                    top_correct=int(sub.top_correct.sum()),
                    mean_outside=sub.outside.mean(),
                )
            )
    return pd.DataFrame(results)


def evaluate(table, features, seed=30):
    """Fit on monolingual explicit rows. Pair order is (world, event, final_seen)."""
    table = table.reset_index(drop=True)
    if set(table.split) != {"fit", "dev"} or not table.render_id.is_unique:
        raise ValueError("Expected unique fit and development rows")
    dev = {}
    for key, group in table[table.split == "dev"].groupby(GROUP):
        ordered = group.sort_values(["world_id", "queried_event", "final_seen"])
        if (
            not np.array_equal(ordered.final_seen, np.tile([0, 1], len(group) // 2))
            or not (
                ordered.groupby(["world_id", "queried_event"]).query_seen.nunique() == 2
            ).all()
        ):
            raise ValueError("Missing opposite-visibility pairs")
        dev[key] = ordered.index.to_numpy()
    ys = {k: table[k].to_numpy() for k in LABELS}
    rng = np.random.default_rng(seed)
    records = []
    # Reuse a single representative of each identical causal prefix to exclude
    # minute padding- or batch-dependent BF16 differences between questions.
    prefix = (
        table.groupby([*GROUP, "world_id", "final_seen"])
        .queried_event.transform("idxmin")
        .to_numpy()
    )

    # One matrix row per distinct causal prefix at inference. Even duplicated
    # inputs can otherwise break exact ties differently in BLAS tail blocks.
    prefixes, inverse = np.unique(prefix, return_inverse=True)

    def fit_source(source):
        train = table.index[
            (table.split == "fit")
            & (table.language == source)
            & (table.query_language == source)
            & (table.template == "explicit")
        ].to_numpy()
        perm = rng.permutation(train)

        def log(pred, label, method, site="none", layer=-1):
            for (target, qlang, template), test in dev.items():
                result = probes.scores(ys[label][test], pred[test])
                result["n_pairs"] = result.pop("n_worlds")
                records.append(
                    dict(
                        source=source,
                        target=target,
                        query_language=qlang,
                        template=template,
                        label=label,
                        method=method,
                        site=site,
                        layer=layer,
                        seed=seed,
                        n_fit=len(train),
                        n_worlds=result["n_pairs"] // 2,
                        **result,
                    )
                )

        def probe(x, method, site, layer=-1):
            gram = probes.kernel(x, train)
            inputs = gram[prefixes] if site == "event_end" else gram
            for label, y in ys.items():
                classes = np.unique(y[train])
                for shuffled in [False, True] if method == "activation" else [False]:
                    truth = y[perm if shuffled else train]
                    decoder = KernelRidge(kernel="precomputed", alpha=0.1)
                    decoder.fit(
                        gram[train],
                        (truth[:, None] == classes).astype(float),
                        sample_weight=compute_sample_weight("balanced", truth),
                    )
                    pred = classes[decoder.predict(inputs).argmax(axis=1)]
                    if site == "event_end":
                        pred = pred[inverse]  # join each prefix to both questions
                    log(pred, label, "shuffled" if shuffled else method, site, layer)

        for label, y in ys.items():
            log(np.full_like(y, np.bincount(y[train]).argmax()), label, "majority")
        log(ys["physical"], "belief", "recency")
        for j, site in enumerate(SITES):
            texts = (
                table.text
                if site == "final"
                else pd.Series(
                    [r.text[: r.spans["event_end"][1]] for r in table.itertuples()]
                )
            )
            for method, params in [
                ("bag_of_characters", {"analyzer": "char"}),
                (
                    "bag_of_words",
                    {"token_pattern": r"[\u3400-\u9fff]|[^\W\d_\u3400-\u9fff]+"},
                ),
            ]:
                bow = CountVectorizer(dtype=np.float32, **params).fit(texts.iloc[train])
                probe(bow.transform(texts).toarray(), method, site)
            probe(
                np.array(
                    [[p[site], p["event1.event_end"]] for p in table.positions],
                    dtype=float,
                ),
                "length_position",
                site,
            )
            for i, layer in enumerate(LAYERS):
                x = features[:, i, j].float().numpy()
                if site == "event_end":
                    x = x[prefix]
                probe(x, "activation", site, layer)
                projection = rng.standard_normal((x.shape[1], 16), dtype=np.float32)
                probe(x @ projection, "random_projection", site, layer)

    for source in probes.LANGUAGES:
        fit_source(source)
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=30)
    args = parser.parse_args()
    path = args.out / "relational-metrics.parquet"
    if path.exists():
        raise FileExistsError(path)
    with threadpool_limits(limits=2):
        table, x = load(args.out, args.seed)
        summary = behavior(table)
        cache.atomic(args.out / "relational-behavior.csv", summary.to_csv(index=False))
        frame = evaluate(table, x, args.seed)
        tmp = path.with_suffix(".partial")
        frame.to_parquet(tmp, index=False)
        tmp.replace(path)
        print(f"{len(frame)} metrics saved to {path}")


if __name__ == "__main__":
    main()
