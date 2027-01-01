"""Prompt-boundary validation and forced-choice scoring."""

import torch


def encode(rows, tok, limit):
    n_choices = len(rows[0]["codes"])
    if n_choices not in (3, 4):
        raise ValueError("Expected three or four options")
    chats = tok.apply_chat_template(
        [[{"role": "user", "content": r["text"]}] for r in rows],
        tokenize=False,
        add_generation_prompt=True,
    )
    full = tok(chats, add_special_tokens=False, return_offsets_mapping=True)
    alternatives = tok(
        [s + c for r, s in zip(rows, chats) for c in r["codes"]],
        add_special_tokens=False,
    )["input_ids"]
    for i, (r, s, ids, offsets) in enumerate(
        zip(rows, chats, full.input_ids, full.offset_mapping, strict=True)
    ):
        start = s.index(r["text"])
        if (
            len(ids) > limit
            or len(r["codes"]) != n_choices
            or r["gold"] not in r["codes"]
        ):
            raise ValueError(r["render_id"])
        choices = alternatives[i * n_choices : (i + 1) * n_choices]
        if (
            any(c[:-1] != ids for c in choices)
            or len({c[-1] for c in choices}) != n_choices
        ):
            raise ValueError("Answer not a distinct one-token continuation")
        pos = {
            name: max(
                j
                for j, (a, b) in enumerate(offsets)
                if a < start + end and b > start + begin
            )
            for name, (begin, end) in r["spans"].items()
        }
        r.update(
            ids=ids,
            tokens=len(ids),
            positions=dict(pos, final=len(ids) - 1),
            chat_offset=start,
            code_ids=[c[-1] for c in choices],
        )


def score(rows, logits):
    logits = logits.float()
    selected = logits.gather(
        1, torch.tensor([r["code_ids"] for r in rows], device=logits.device)
    )
    raw = (selected - logits.logsumexp(1, keepdim=True)).exp()
    result = []
    for r, s, p, top in zip(
        rows, selected.tolist(), raw.tolist(), logits.argmax(-1).tolist(), strict=True
    ):
        j = r["codes"].index(r["gold"])
        pred = r["codes"][s.index(max(s))]
        result.append(
            {
                "pred": pred,
                "correct": pred == r["gold"],
                "top": top,
                "logits": s,
                "probabilities": p,
                "outside": max(0.0, 1 - sum(p)),
                "margin": s[j] - max(s[:j] + s[j + 1 :]),
            }
        )
    return result
