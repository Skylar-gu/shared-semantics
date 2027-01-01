"""Frozen local inference. Optional QWEN_PATH points to a verified snapshot."""

import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def source(cfg):
    local = os.getenv("QWEN_PATH")
    return {
        "pretrained_model_name_or_path": local or cfg["model"],
        "revision": None if local else cfg["revision"],
        "local_files_only": bool(local),
    }


def tokenizer(cfg):
    return AutoTokenizer.from_pretrained(
        **source(cfg), padding_side="left", use_fast=True
    )


def load(cfg):
    return (
        AutoModelForCausalLM.from_pretrained(
            **source(cfg),
            dtype=torch.bfloat16,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
    )


def inputs(rows, tok, device):
    n = max(len(r["ids"]) for r in rows)
    ids = []
    masks = []
    for r in rows:
        k = n - len(r["ids"])
        ids.append([tok.pad_token_id] * k + r["ids"])
        masks.append([0] * k + [1] * len(r["ids"]))
    mask = torch.tensor(masks, device=device)
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": mask,
        "position_ids": (mask.cumsum(-1) - 1).clamp(min=0),
        "use_cache": False,
    }


def positions(rows, site):
    return [r["positions"][site] - len(r["ids"]) for r in rows]
