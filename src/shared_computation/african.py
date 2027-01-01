"""One-move screening drafts. Independent speaker verification pending.

Only pilot vocabulary is supported. Preserve Unicode marks, paired histories,
abstract roles, choice permutations and simulator answers across languages.
"""

from hashlib import sha256
from string import Formatter
from unicodedata import normalize

from .generate import worlds

LANGUAGES = ("sw", "ha", "yo")
QUERIES = ("observer", "physical", "mover", "unrelated")
# IDs are aligned to the original pilot's lexical banks.
NAMES = {
    "sw": ("Asha", "Juma", "Neema", "Baraka"),
    "ha": ("Amina", "Musa", "Zainab", "Ali"),
    "yo": ("Bísí", "Adé", "Títí", "Túndé"),
}
OBJECTS = {
    "sw": ("ufunguo", "sarafu", "pete", "saa ya mkononi"),
    "ha": ("makulli", "tsabar kuɗi", "zobe", "agogon hannu"),
    "yo": ("kọ́kọ́rọ́", "owó ẹyọ", "òrùka", "aago ọwọ́"),
}
COLORS = {
    "sw": ("nyekundu", "ya bluu", "ya kijani", "ya njano", "nyeusi", "nyeupe"),
    "ha": ("ja", "shuɗi", "kore", "rawaya", "baƙi", "fari"),
    "yo": ("pupa", "búlúù", "ewé", "yẹ̀lò", "dúdú", "funfun"),
}
BOX = {
    "sw": "sanduku la rangi {}",
    "ha": "akwati mai launin {}",
    "yo": "àpótí aláwọ̀ {}",
}


def _templates(lang, agents, objects, mover, query_object, visible):
    if lang == "sw":
        # The key agrees with U-, the other pilot nouns with I-.
        prefix = ["u" if i == 0 else "i" for i in objects]
        intro = (
            "Mtu hujua kwamba kitu kimehamishwa ikiwa tu amekihamisha mwenyewe au ameona kikihamishwa. "
            "Jibu kwa herufi moja tu.\n"
            "{first} na {second} wote wawili walijua kwamba mwanzoni {obj0} "
            + prefix[0]
            + "likuwa ndani ya {loc0} na {obj1} "
            + prefix[1]
            + "likuwa ndani ya {loc1}."
        )
        move = " {mover} alihamisha {object} hadi ndani ya {destination}. {observer} {visibility} kitendo hicho{event_end}"
        verb = "aliona" if visible else "hakuona"
        where = "{item} " + prefix[query_object] + "ko ndani ya sanduku gani?"
        return intro, move, verb, "{agent} anafikiri " + where, "Kwa kweli, " + where
    if lang == "ha":
        # Boko orthography. Independently mark the mover and the observer.
        subject = ["ta" if i in (0, 2) else "ya" for i in agents]
        location = ["tana" if i == 1 else "yana" for i in objects]
        intro = (
            "Mutum yana sanin an sauya wa abu wuri ne kawai idan shi ne ya yi hakan ko kuma ya gani. "
            "Amsa da harafi ɗaya kawai.\n"
            "{first} da {second} dukansu sun san cewa da farko {obj0} "
            + location[0]
            + " cikin {loc0}, {obj1} kuma "
            + location[1]
            + " cikin {loc1}."
        )
        move = (
            " {mover} "
            + subject[mover]
            + " matsar da {object} zuwa cikin {destination}. "
            "{observer} {visibility}{event_end}"
        )
        observer = subject[1 - mover]
        if visible:
            verb = observer + " ga wannan canjin"
        else:
            verb = ("ba ta" if observer == "ta" else "bai") + " ga wannan canjin ba"
        where = "{item} " + location[query_object] + " cikin wane akwati?"
        return intro, move, verb, "A tunanin {agent}, " + where, "A zahiri, " + where
    if lang == "yo":
        intro = (
            "Ẹnì kọ̀ọ̀kan mọ̀ pé a ti gbé nǹkan kúrò ní ibi kan sí ibòmíràn kìkì bí òun fúnra rẹ̀ bá gbé e tàbí bí ó bá rí i tí wọ́n gbé e. "
            "Dáhùn pẹ̀lú lẹ́tà kan ṣoṣo.\n"
            "{first} àti {second} mọ̀ pé ní ìbẹ̀rẹ̀, {obj0} wà nínú {loc0} àti pé {obj1} wà nínú {loc1}."
        )
        move = " {mover} gbé {object} lọ sínú {destination}. {observer} {visibility} i tí wọ́n gbé e{event_end}"
        verb = "rí" if visible else "kò rí"
        return (
            intro,
            move,
            verb,
            "Nínú àpótí wo ni {agent} rò pé {item} wà?",
            "Ní tòótọ́, nínú àpótí wo ni {item} wà?",
        )
    raise ValueError("Unsupported language")


def render(world, language, query, visible):
    if world["split"] != "pilot" or len(world["variants"]["0"]["events"]) != 1:
        raise ValueError("Only one-move pilot worlds")
    return render_one_move(world, language, query, visible)


def render_one_move(world, language, query, visible):
    """Reuse the pilot vocabulary for one-move fit and development stories."""
    if world["split"] not in ("pilot", "fit", "dev"):
        raise ValueError("Unsupported split")
    if any(len(v["events"]) != 1 for v in world["variants"].values()):
        raise ValueError("Only one-move worlds")
    if query not in QUERIES or language not in LANGUAGES:
        raise ValueError("Unsupported question or language")
    for field, bank in (("agents", NAMES), ("objects", OBJECTS), ("locations", COLORS)):
        if any(i not in range(len(bank[language])) for i in world[field]):
            raise ValueError(f"{field} outside the pilot vocabulary")
    variant = world["variants"][str(int(visible))]
    event = variant["events"][0]
    m, o = event["mover"], event["object"]
    agent = m if query == "mover" else 1 - m
    item = 1 - o if query == "unrelated" else o
    names = [NAMES[language][i] for i in world["agents"]]
    objects = [OBJECTS[language][i] for i in world["objects"]]
    boxes = [BOX[language].format(COLORS[language][i]) for i in world["locations"]]
    intro, move, verb, belief, physical = _templates(
        language, world["agents"], world["objects"], m, item, visible
    )
    text = ""
    spans = {}

    def append(template, prefix="", **fields):
        nonlocal text
        for literal, key, _, _ in Formatter().parse(template):
            text += normalize("NFC", literal)
            if key:
                value = normalize("NFC", fields[key])
                spans[prefix + key] = [len(text), len(text) + len(value)]
                text += value

    a, b = world["mention_order"]
    x, y = world["initial"]
    append(
        intro,
        first=names[a],
        second=names[b],
        obj0=objects[0],
        obj1=objects[1],
        loc0=boxes[x],
        loc1=boxes[y],
    )
    append(
        move,
        "event1.",
        mover=names[m],
        object=objects[o],
        destination=boxes[event["destination"]],
        observer=names[1 - m],
        visibility=verb,
        event_end=".",
    )
    for role in (
        "mover",
        "object",
        "destination",
        "observer",
        "visibility",
        "event_end",
    ):
        spans[role] = spans["event1." + role]
    append(
        "\n" + (physical if query == "physical" else belief),
        "query.",
        agent=names[agent],
        item=objects[item],
    )
    codes, order = world["codes"], world["choice_order"]
    mapping = dict(zip(codes, order, strict=True))
    text += "\n" + "   ".join(
        f"{letter}: {normalize('NFC', boxes[j])}" for letter, j in mapping.items()
    )
    return {
        "world_id": world["world_id"],
        "render_id": f"{world['world_id']}-{language}-{language}-explicit-{int(visible)}-{query}",
        "language": language,
        "query_language": language,
        "template": "explicit",
        "query": query,
        "visible": visible,
        "text": text,
        "spans": spans,
        "prompt_checksum": sha256(text.encode()).hexdigest(),
        "codes": codes,
        "choice_order": order,
        "code_to_index": mapping,
        "gold": codes[order.index(variant["answers"][query])],
        "event_index": 1,
        "query_agent": None if query == "physical" else agent,
        "query_object": item,
    }


def panel(seed):
    return [
        render(w, lang, q, v)
        for w in worlds(seed)
        for lang in LANGUAGES
        for v in (False, True)
        for q in QUERIES
    ]
