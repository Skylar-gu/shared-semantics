"""Exploratory one-move Kiswahili drafts, pending independent speaker review."""

from hashlib import sha256
from string import Formatter

from shared_computation import african
from shared_computation.generate import worlds

REMINDERS = {
    "sw": "Jibu kwa herufi moja tu.",
    "en": "Answer with one option letter only.",
}


def _story(row, named):
    """Split the opening into shorter sentences while retaining the pilot rule."""
    text, spans = row["text"], row["spans"]
    fields = {k: text[a:b] for k, (a, b) in spans.items()}
    fields["obj1"] = fields["obj1"].capitalize()
    agreement = "u" if fields["obj0"] == "ufunguo" else "i"
    pattern = (
        "Mwanzoni, {obj0} " + agreement + "likuwa ndani ya {loc0}. "
        "{obj1} ilikuwa ndani ya {loc1}. "
        "{first} na {second} wote wawili walijua vitu hivyo vilikuwa wapi. "
        "Kisha {mover} alihamisha {object} hadi ndani ya {destination}. "
        "{observer} {visibility} "
    )
    if named:
        fields["visibility"] = "alimwona" if row["visible"] else "hakumwona"
        fields["cue.mover"] = fields["mover"]
        fields["cue.object"] = fields["object"]
        pattern += "{cue.mover} akihamisha {cue.object}{event_end}"
    else:
        pattern += "kitendo hicho{event_end}"

    result = text.split("\n", 1)[0] + "\n"
    offsets = {}
    for literal, role, _, _ in Formatter().parse(pattern):
        result += literal
        if role:
            value = fields[role]
            offsets[role] = [len(result), len(result) + len(value)]
            result += value
    for role in spans:
        if role.startswith("event1."):
            offsets[role] = offsets[role.removeprefix("event1.")]
    # Use the exact same question and options, updating the query offsets.
    end = spans["event_end"][1]
    shift = len(result) - end
    for role, (a, b) in spans.items():
        if role.startswith("query."):
            offsets[role] = [a + shift, b + shift]
    return result + text[end:], offsets


def panels(seed):
    for world in worlds(seed):
        for query in african.QUERIES:
            for visible in (False, True):
                row = african.render(world, "sw", query, visible)
                versions = {
                    "short": _story(row, False),
                    "named": _story(row, True),
                }
                if query in ("observer", "physical"):
                    versions["original"] = row["text"], row["spans"]
                for version, (body, spans) in versions.items():
                    for lang, reminder in REMINDERS.items():
                        template = f"{version}-{lang}"
                        text = body + "\n" + reminder
                        yield {
                            **row,
                            "template": template,
                            "render_id": f"{row['render_id']}-{template}",
                            "story": version,
                            "reminder_language": lang,
                            "text": text,
                            "spans": spans,
                            "prompt_checksum": sha256(text.encode()).hexdigest(),
                        }
