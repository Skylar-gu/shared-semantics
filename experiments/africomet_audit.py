"""Translation quality and adversarial checks on existing one-move prompts."""

import argparse
import csv
import hashlib
import json
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from experiments.stage_africomet import DEST, verify
from shared_computation import african, render
from shared_computation.generate import worlds

REVIEW = Path("reports/review")


def parallel(w, lang, q, v):
    a = african.render(w, lang, q, v)
    en = render.render(w, "en", "explicit", q, v)
    if a["gold"] != en["gold"] or a["code_to_index"] != en["code_to_index"]:
        raise ValueError("Mismatched labels")
    text = en["text"]
    for i, name in enumerate(african.NAMES[lang]):
        text = text.replace(render.NAMES["en"].split()[i], name)
    return text, a


def parts(text):
    rule, story, question, options = text.splitlines()
    opening, move, cue = story.split(". ")
    return {
        "rule": rule,
        "opening": opening + ".",
        "move": move + ".",
        "cue": cue,
        "question": question,
        "options": options,
    }


def examples(*, observer_panel=False):
    ids = {}
    for lang in african.LANGUAGES:
        with (REVIEW / f"{lang}.csv").open() as f:
            ids[lang] = {r["id"]: r["story_and_question"] for r in csv.DictReader(f)}
    seen = set()
    for w in worlds(30):
        for lang in african.LANGUAGES:
            for q in african.QUERIES:
                for v in [False, True]:
                    src, row = parallel(w, lang, q, v)
                    mt = row["text"]
                    idx = hashlib.sha256(mt.encode()).hexdigest()[:12]
                    source, target = parts(src), parts(mt)
                    alt = parallel(w, lang, q, not v)[1]["text"]
                    if idx in ids[lang]:
                        assert ids[lang][idx] == mt
                        seen.add(idx)
                    if observer_panel:
                        if q != "observer":
                            continue
                        source, target = {"full": src}, {"full": mt}
                    elif idx in ids[lang]:
                        source["full"] = src
                        target["full"] = mt
                    for key, text in source.items():
                        wrong = None
                        if key in ("cue", "full"):
                            wrong = alt if key == "full" else parts(alt)["cue"]
                        elif key == "question" and q in ("mover", "observer"):
                            other = "mover" if q == "observer" else "observer"
                            wrong = parts(parallel(w, lang, other, v)[1]["text"])[
                                "question"
                            ]
                        if wrong == target[key]:
                            raise ValueError("No semantic contrast")
                        yield {
                            "id": idx,
                            "lang": lang,
                            "world": w["world_id"],
                            "query": q,
                            "visible": v,
                            "part": key,
                            "src": text,
                            "mt": target[key],
                            "wrong": wrong,
                        }
    if len(seen) != 48:
        raise ValueError("Missing or repeated review ID")


def get_model():
    from comet.models.regression.referenceless import ReferencelessRegression

    cfg = yaml.safe_load((DEST / "hparams.yaml").read_text())
    assert cfg.pop("class_identifier") == "referenceless_regression_metric"
    cfg.update(
        pretrained_model=str(DEST), load_pretrained_weights=False, local_files_only=True
    )
    checkpoint = torch.load(
        DEST / "checkpoints/model.ckpt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    model = ReferencelessRegression(**cfg).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model


@torch.inference_mode()
def score(model, rows):
    pairs = sorted(
        {(r["src"], s) for r in rows for s in [r["mt"], r["wrong"]] if s is not None},
        key=lambda x: (max(map(len, x)), x),
    )
    print("Distinct source and translation pairs", len(pairs), flush=True)
    values = {}
    for i, group in enumerate(batched(pairs, 8)):
        samples = [{"src": src, "mt": mt} for src, mt in group]
        for field in ("src", "mt"):
            if (
                max(
                    map(
                        len,
                        model.encoder.tokenizer(
                            [r[field] for r in samples], truncation=False
                        ).input_ids,
                    )
                )
                > 512
            ):
                raise ValueError("Would truncate")
        inputs = model.prepare_sample(samples, stage="predict")
        results = model(**inputs).score.tolist()
        if not np.isfinite(results).all():
            raise ValueError("Nonfinite QE score")
        values.update(zip(group, results, strict=True))
        if i % 20 == 0:
            print("Scored", len(values), flush=True)
    for r in rows:
        r["score"] = values[r["src"], r["mt"]]
        r["foil"] = values.get((r["src"], r["wrong"]))
    return pd.DataFrame(rows)


def summarize(table):
    for (lang, part), g in table.groupby(["lang", "part"]):
        unique = g.drop_duplicates(["src", "mt"])
        errors = g.dropna(subset=["foil"]).drop_duplicates(["src", "mt", "wrong"])
        delta = errors.score - errors.foil
        yield {
            "lang": lang,
            "part": part,
            "uses": len(g),
            "distinct": len(unique),
            "mean": unique.score.mean(),
            "min": unique.score.min(),
            "max": unique.score.max(),
            "comparisons": len(delta),
            "preferred": int((delta > 0).sum()),
            "ties": int((delta == 0).sum()),
            "mean_delta": delta.mean(),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--observer-panel", action="store_true")
    args = parser.parse_args()
    rows = list(examples(observer_panel=args.observer_panel))
    print(len(rows), flush=True)
    if args.validate:
        return
    import comet
    import transformers

    manifest = {
        "observer_panel": args.observer_panel,
        "models": verify(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "comet": comet.__version__,
        "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "panel": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    table = score(get_model(), rows)
    table.to_parquet(args.out / "scores.parquet", index=False)
    result = pd.DataFrame(summarize(table))
    result.to_csv(args.out / "summary.csv", index=False)
    table.drop_duplicates(["lang", "part", "src", "mt", "wrong"]).to_csv(
        args.out / "distinct.csv", index=False
    )
    (args.out / "status.json").write_text(
        json.dumps(
            {
                "complete": True,
                "prompts": int(table.id.nunique()),
                "speaker_approved": False,
            }
        )
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
