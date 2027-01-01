"""Reorder existing monolingual tasks without rewriting any question."""

from hashlib import sha256


def rearrange(target, conventional, layout):
    text = target["text"]
    story, question, choices, reminder = text.rsplit("\n", 3)
    tail = f"{question}\n{choices}\n{reminder}"
    examples = ""
    if conventional:
        assert conventional["text"].endswith("\n\n" + text)
        examples = conventional["text"][: -len(text) - 2]
    shift = 0
    if layout == "repeat_control" and not conventional:
        rendered = text + "\n\n" + tail
    elif layout == "between" and examples:
        rendered = story + "\n" + examples + "\n\n" + tail
        shift = len(rendered) - len(text)
    elif layout in ("after", "repeat") and examples:
        rendered = text + "\n\n" + examples
        if layout == "repeat":
            rendered += "\n\n" + tail
    else:
        raise ValueError(layout)
    arm = layout + "_" + conventional["template"] if conventional else layout
    spans = {}
    for k, (a, b) in target["spans"].items():
        offset = shift if a >= len(story) else 0
        spans[k] = [a + offset, b + offset]
        assert rendered[a + offset : b + offset] == text[a:b]
    return {
        **target,
        "text": rendered,
        "template": arm,
        "spans": spans,
        "render_id": target["render_id"] + "-" + arm,
        "prompt_checksum": sha256(rendered.encode()).hexdigest(),
        "examples": conventional["examples"] if conventional else [],
    }
