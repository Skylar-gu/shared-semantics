"""One-move prompt variants. Keep the original instructions and option codes.

The word reminder is a wording diagnostic. Scores still refer to the displayed
letters. Examples are complete answered tasks within the same user message.
"""

from hashlib import sha256

from . import african, render

LANGUAGES = ("en", "fr", "zh", *african.LANGUAGES)
# Drafts in option-letter, letter and word order. See the review sheet.
LINES = {
    "en": (
        "Answer with one option letter only.",
        "Answer with one letter only.",
        "Answer with one word only.",
    ),
    "fr": (
        "Réponds uniquement par la lettre de l’option choisie.",
        "Réponds par une seule lettre.",
        "Réponds par un seul mot.",
    ),
    "zh": ("请只回答所选选项的字母。", "请只回答一个字母。", "请只回答一个词。"),
    "sw": (
        "Jibu kwa herufi ya chaguo lako tu.",
        "Jibu kwa herufi moja tu.",
        "Jibu kwa neno moja tu.",
    ),
    "ha": (
        "Amsa da harafin zaɓinka kawai.",
        "Amsa da harafi ɗaya kawai.",
        "Amsa da kalma ɗaya kawai.",
    ),
    "yo": (
        "Dáhùn pẹ̀lú lẹ́tà àṣàyàn rẹ nìkan.",
        "Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.",
        "Dáhùn pẹ̀lú ọ̀rọ̀ kan ṣoṣo.",
    ),
}


def suffix(lang, arm):
    option, letter, word = LINES[lang]
    return {
        "original": "",
        "local": "\n" + option,
        "fewshot": "\n" + option,
        "letter": "\n" + letter,
        "word": "\n" + word,
        "reminder": "\n" + LINES["en"][0],
    }[arm]


def _base(world, lang, query, visible):
    if lang not in LANGUAGES or query not in african.QUERIES:
        raise ValueError("Unsupported language or query")
    if world["split"] not in ("pilot", "fit", "dev"):
        raise ValueError("Unsupported split")
    if any(len(v["events"]) != 1 for v in world["variants"].values()):
        raise ValueError("Only one-move worlds")
    if lang in african.LANGUAGES:
        return african.render_one_move(world, lang, query, visible)
    return render.render(world, lang, "explicit", query, visible)


def record(world, lang, query, visible, arm, examples=()):
    """Return a score.encode row with spans for the final unanswered story."""
    if arm not in ("original", "local", "fewshot", "letter", "word", "reminder"):
        raise ValueError(f"Unknown prompt arm {arm}")
    examples = tuple(examples)
    if bool(examples) != (arm == "fewshot"):
        raise ValueError("Supply examples exactly for the fewshot arm")
    if examples and world["split"] == "pilot":
        raise ValueError("Keep pilot and main worlds separate")
    row = _base(world, lang, query, visible)
    used = {world["world_id"]}
    demos = []
    for sample, seen in examples:
        if sample["split"] != "fit" or sample["world_id"] in used:
            raise ValueError(
                "Examples must be distinct fit worlds excluding the target"
            )
        used.add(sample["world_id"])
        demos.append(_base(sample, lang, query, seen))
    prefix = "".join(
        r["text"] + suffix(lang, "local") + "\n" + r["gold"] + "\n\n" for r in demos
    )
    text = prefix + row["text"] + suffix(lang, arm)
    offset = len(prefix)
    checksum = sha256(text.encode()).hexdigest()
    return {
        **row,
        "template": arm,
        "render_id": row["render_id"]
        + "-"
        + arm
        + ("-" + checksum[:16] if demos else ""),
        "examples": [r["render_id"] for r in demos],
        "text": text,
        "spans": {k: [a + offset, b + offset] for k, (a, b) in row["spans"].items()},
        "prompt_checksum": checksum,
    }


def prompt(world, lang, query, visible, arm, examples=()):
    """Return the unwrapped user message for a prompt arm."""
    return record(world, lang, query, visible, arm, examples)["text"]
