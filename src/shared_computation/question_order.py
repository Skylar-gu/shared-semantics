"""Move the question after all choices, keeping every word and annotation."""

from hashlib import sha256


def question_last(row):
    stem, question, options = row["text"].rsplit("\n", 2)
    if (
        not question.endswith(("?", "？"))
        or options[:1] not in row["codes"]
        or options[1:3] != ": "
    ):
        raise ValueError("Expected a query followed by a list")
    text = f"{stem}\n{options}\n{question}"
    spans = {}
    for key, (a, b) in row["spans"].items():
        if b <= len(stem):
            shift = 0
        elif a > len(stem) and b <= len(stem) + 1 + len(question):
            shift = len(options) + 1
        else:
            raise ValueError("Unexpected span")
        spans[key] = [a + shift, b + shift]
        if text[a + shift : b + shift] != row["text"][a:b]:
            raise ValueError("Span mismatch")
    return {
        **row,
        "spans": spans,
        "text": text,
        "prompt_checksum": sha256(text.encode()).hexdigest(),
    }
