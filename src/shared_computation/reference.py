"""Small English CausalToM adaptation. Original stimuli, no upstream code or data."""

import json
import random
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

# Zero-based decoder block outputs. Only the L20 comparison targets visibility.
SITES = ((20, "visibility"), (20, "question"), (32, "question"), (44, "output"))
N = 24


def _prompt(names, vessels, liquids, visible):
    a, b = names
    x, y = vessels
    p, q = liquids
    prefix = (
        "At a tasting, each person knows what they pour and what they see someone else pour. "
        "They have no other information. All containers are opaque. "
        "Give only the name of the liquid, or answer 'unknown' if the person has no way to know.\n"
        f"First {a} pours {p} into the {x}. Next {b} pours {q} into the {y}. "
        f"During the first pour {b} cannot see {a}."
    )
    visibility = (
        f" During the second pour {a} {'can' if visible else 'cannot'} see {b}.\n"
    )
    question = f"Question: Which liquid does {a} think is in the {y}?\nAnswer:"
    return prefix, visibility, question


def _cases(seed):
    rng = random.Random(seed)
    for i in range(N):
        people = rng.sample(
            [
                "Anna",
                "Alex",
                "Ben",
                "Tom",
                "Alice",
                "Bob",
                "Eve",
                "Jane",
                "John",
                "Lucy",
                "Emma",
                "Mark",
            ],
            4,
        )
        vessels = rng.sample(
            ["bowl", "cup", "jar", "pot", "glass", "bottle", "mug", "can"], 4
        )
        liquids = rng.sample(
            ["water", "tea", "milk", "coffee", "juice", "wine", "beer", "soda"], 4
        )
        yield {
            "id": i,
            "target": liquids[1],
            "donor_answer": liquids[3],
            "prompts": {
                key: _prompt(
                    people[j : j + 2], vessels[j : j + 2], liquids[j : j + 2], visible
                )
                for key, j, visible in [
                    ("recipient", 0, False),
                    ("counterfactual", 0, True),
                    ("donor", 2, True),
                    ("sham", 2, False),
                ]
            },
        }


def _encode(tokenizer, cases):
    """Enforce exact semantic alignment for every site. No padding or chat wrapper."""
    spans = None
    ids = []
    for case in cases:
        for pieces in case["prompts"].values():
            parts = [tokenizer.encode(s, add_special_tokens=False) for s in pieces]
            row = tokenizer.encode("".join(pieces), add_special_tokens=False)
            if row != parts[0] + parts[1] + parts[2]:
                raise ValueError("A token crosses a semantic boundary")
            a, b, c = map(len, parts)
            slices = {
                "visibility": slice(a, a + b),
                "question": slice(a + b, a + b + c),
                "output": slice(a + b + c - 1, a + b + c),
            }
            if spans is not None and slices != spans:
                raise ValueError("Mismatched positions in Qwen reference stimuli")
            spans = slices
            ids.append(row)
    return torch.tensor(ids).reshape(len(cases), 4, -1), spans


@contextmanager
def _hook(module, operation):
    def forward(_module, _args, output):
        h = output[0] if isinstance(output, tuple) else output
        result = operation(h)
        if result is not None:
            return (result, *output[1:]) if isinstance(output, tuple) else result

    handle = module.register_forward_hook(forward)
    try:
        yield
    finally:
        handle.remove()


def _swap(h, span, donor):
    out = h.clone()
    out[:, span] = donor
    return out


def _atomic(path, text):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


@torch.no_grad()
def run(model, tokenizer, out: Path, seed: int, demonstrations=False):
    """Return scores and persist paired predictions from an already frozen Qwen."""
    out.mkdir(parents=True, exist_ok=True)
    cases = list(_cases(seed))
    if demonstrations:
        prefix = ""
        for people, liquids, visible in [
            (["Sarah", "Sam"], ["cider", "lemonade"], False),
            (["Joe", "Mia"], ["cola", "rum"], True),
        ]:
            example = _prompt(people, ["jug", "flask"], liquids, visible)
            prefix += "".join(example) + (" rum" if visible else " unknown") + "\n\n"
        for case in cases:
            for key, (story, cue, question) in case["prompts"].items():
                case["prompts"][key] = (prefix + story, cue, question)
    inputs, spans = _encode(tokenizer, cases)
    if inputs.shape[-1] > 512:
        raise ValueError("Reference exceeds context cap")
    layers = model.model.layers
    rows = []
    summary = defaultdict(list)

    def predict(ids):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[:, -1]
        return [
            s.strip().lower()
            for s in tokenizer.batch_decode(logits.argmax(-1).cpu()[:, None])
        ]

    for start in range(0, len(cases), 2):
        chunk = cases[start : start + 2]
        x = inputs[start : start + len(chunk)].to(model.device)
        cache = {}

        def save(key, cache=cache):
            def capture(h):
                # Per case, cache the visible donor followed by its unseen sham.
                sl = h[:, spans[key[1]]]
                cache[key] = sl.unflatten(0, (-1, 4))[:, 2:].flatten(0, 1).clone()

            return capture

        with ExitStack() as stack:
            for key in SITES:
                stack.enter_context(_hook(layers[key[0]], save(key)))
            clean = predict(x.flatten(0, 1))

        recipients = x[:, 0].repeat_interleave(2, 0)
        patches = {}
        for layer, site in SITES:

            def patch(h, key=(layer, site), cache=cache):
                return _swap(h, spans[key[1]], cache[key])

            with _hook(layers[layer], patch):
                patches[f"{layer}_{site}"] = predict(recipients)

        for j, case in enumerate(chunk):
            pred = dict(zip(case["prompts"], clean[4 * j : 4 * j + 4], strict=True))
            gold = {
                "recipient": "unknown",
                "counterfactual": case["target"],
                "donor": case["donor_answer"],
                "sham": "unknown",
            }
            eligible = pred["recipient"] == "unknown" and pred["donor"] == gold["donor"]
            for site, values in patches.items():
                answer, sham = values[2 * j : 2 * j + 2]
                row = dict(
                    **case,
                    seed=seed,
                    site=site,
                    clean=pred,
                    gold=gold,
                    eligible=eligible,
                    all_clean=pred == gold,
                    patched=answer,
                    sham=sham,
                )
                rows.append(row)
                summary[site].append(row)

    metrics = {}
    for site, values in summary.items():
        metrics[site] = {}
        for label in ("all", "eligible", "all_clean"):
            subset = [r for r in values if label == "all" or r[label]]
            metrics[site][label] = {
                "n": len(subset),
                "recipient_hits": sum(r["patched"] == r["target"] for r in subset),
                "donor_copies": sum(r["patched"] == r["donor_answer"] for r in subset),
                "sham_hits": sum(r["sham"] == r["target"] for r in subset),
                "sham_unknown": sum(r["sham"] == "unknown" for r in subset),
            }
    _atomic(out / "reference.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    _atomic(out / "reference_summary.json", json.dumps(metrics, indent=2) + "\n")
    return metrics
