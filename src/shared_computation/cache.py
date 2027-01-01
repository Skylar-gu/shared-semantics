import json
import os
from contextlib import ExitStack, contextmanager

import torch

from .model import positions


def atomic(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(content, str):
        tmp.write_text(content)
    else:
        torch.save(content, tmp)
    os.replace(tmp, path)


def save(path, data):
    atomic(path, json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False))


@contextmanager
def capture(model, rows, layers, sites):
    values = []
    cols = torch.tensor([positions(rows, s) for s in sites], device=model.device).T
    idx = torch.arange(len(rows), device=model.device)[:, None]

    def collect(module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        values.append(h[idx, cols].detach())

    with ExitStack() as stack:
        for i in layers:
            stack.callback(model.model.layers[i].register_forward_hook(collect).remove)
        yield values
