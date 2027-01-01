"""Surface realization with half-open Unicode offsets in the unwrapped user text."""

import hashlib
from string import Formatter

NAMES = {
    "en": "Alice Bob Emma Paul Nina Tom Lisa Max",
    "fr": "Alice Bob Emma Paul Nina Tom Lisa Max",
    "zh": "小梅 小杰 小林 小芳 小云 小刚 小丽 小明",
}
OBJECTS = {
    "en": "the key|the coin|the ring|the watch|the pen|the card|the ball|the spoon",
    "fr": "la clé|la pièce|la bague|la montre|le stylo|la carte|la balle|la cuillère",
    "zh": "钥匙|硬币|戒指|手表|钢笔|卡片|球|勺子",
}
COLORS = {
    "en": "red blue green yellow black white pink purple orange brown gray beige",
    "fr": "rouge bleue verte jaune noire blanche rose violette orange marron grise beige",
    "zh": "红 蓝 绿 黄 黑 白 粉 紫 橙 棕 灰 米",
}

INTRO = {
    "en": "People only know about moves they make or see. Answer with a single letter.\n{first} and {second} both know the starting locations: {obj0} is in {loc0} and {obj1} is in {loc1}.",
    "fr": "Chaque personne ne connaît que les déplacements qu’elle fait ou qu’elle voit. Réponds par une seule lettre.\n{first} et {second} connaissent les positions de départ : {obj0} est dans {loc0} et {obj1} est dans {loc1}.",
    "zh": "每个人只知道自己做过或亲眼看到的移动。请只回答一个字母。\n{first}和{second}都知道最初的位置：{obj0}在{loc0}里，{obj1}在{loc1}里。",
}
MOVE = {
    "en": " {mover} moves {object} to {destination}. {observer} {visibility} this move{event_end}",
    "fr": " {mover} déplace {object} dans {destination}. {observer} {visibility} ce déplacement{event_end}",
    "zh": "{mover}把{object}移到了{destination}里。{observer}{visibility}这次移动{event_end}",
}
VISIBILITY = {
    "explicit": {
        "en": ("does not see", "sees"),
        "fr": ("ne voit pas", "voit"),
        "zh": ("没有看到", "看到了"),
    },
    "paraphrase": {
        "en": ("misses", "witnesses"),
        "fr": ("n’assiste pas à", "assiste à"),
        "zh": ("错过了", "目睹了"),
    },
}
QUESTIONS = {
    "en": {
        "belief": "Where does {agent} think {item} is?",
        "physical": "Where is {item} really?",
        "visibility": "Did {agent} see the last move?",
        "object": "What was moved last?",
        "actor": "Who made the last move?",
        "role": "Whose belief is the question “Where does {agent} think {item} is?” asking about?",
        "last": "Which move of {item} did {agent} last see or make?",
    },
    "fr": {
        "belief": "Selon {agent}, où se trouve {item} ?",
        "physical": "Où se trouve réellement {item} ?",
        "visibility": "Est-ce que {agent} a vu le dernier déplacement ?",
        "object": "Quel objet a été déplacé en dernier ?",
        "actor": "Qui a effectué le dernier déplacement ?",
        "role": "La question « Selon {agent}, où se trouve {item} ? » porte sur le point de vue de qui ?",
        "last": "Quel est le dernier déplacement de cet objet ({item}) que {agent} a vu ou effectué ?",
    },
    "zh": {
        "belief": "{agent}认为{item}在哪个盒子里？",
        "physical": "{item}实际上在哪个盒子里？",
        "visibility": "{agent}看到最后一次移动了吗？",
        "object": "最后被移动的是什么物品？",
        "actor": "最后一次是谁移动了物品？",
        "role": "“{agent}认为{item}在哪个盒子里？”问的是谁的看法？",
        "last": "{agent}最后一次亲眼看到或亲自移动{item}是第几次移动？",
    },
}
YES_NO = {
    "en": ["Yes", "No", "Unknown"],
    "fr": ["Oui", "Non", "On ne sait pas"],
    "zh": ["是", "否", "无法确定"],
}


def vocabulary(w, lang):
    names = [NAMES[lang].split()[i] for i in w["agents"]]
    objects = [OBJECTS[lang].split("|")[i] for i in w["objects"]]
    fmt = {"en": "the {} box", "fr": "la boîte {}", "zh": "{}色盒子"}[lang]
    palette = COLORS[lang]
    labels = palette.split() if isinstance(palette, str) else palette
    boxes = [fmt.format(labels[i]) for i in w["locations"]]
    return names, objects, boxes


def render(w, language, template, query, visible, query_language=None):
    text, spans = "", {}

    def append(pattern, prefix="", **fields):
        nonlocal text
        for literal, key, _, _ in Formatter().parse(pattern):
            text += literal
            if key:
                start = len(text)
                text += fields[key]
                spans[prefix + key] = [start, len(text)]

    names, objects, boxes = vocabulary(w, language)
    a, b = w["mention_order"]
    x, y = w["initial"]
    append(
        INTRO[language],
        first=names[a],
        second=names[b],
        obj0=objects[0],
        obj1=objects[1],
        loc0=boxes[x],
        loc1=boxes[y],
    )
    variant = w["variants"][str(int(visible))]
    for index, e in enumerate(variant["events"], 1):
        m, o = e["mover"], e["object"]
        prefix = f"event{index}."
        append(
            MOVE[language],
            prefix,
            mover=names[m],
            object=objects[o],
            destination=boxes[e["destination"]],
            observer=names[1 - m],
            visibility=VISIBILITY[template][language][e["visible"]],
            event_end="。" if language == "zh" else ".",
        )
    for role in (
        "mover",
        "object",
        "destination",
        "observer",
        "visibility",
        "event_end",
    ):
        spans[role] = spans[prefix + role]
    qlang = query_language or language
    # Keep proper names identical in code-switched questions.
    _, items, places = vocabulary(w, qlang)
    agent = m if query == "mover" else 1 - m
    obj = 1 - o if query == "unrelated" else o
    qtype = "belief" if query in ("observer", "mover", "unrelated") else query
    append(
        "\n" + QUESTIONS[qlang][qtype], "query.", agent=names[agent], item=items[obj]
    )
    unknown = YES_NO[qlang][-1]
    choices = {
        "actor": names + [unknown],
        "role": names + [unknown],
        "object": items + [unknown],
        "visibility": YES_NO[qlang],
        "last": [{"en": "None", "zh": "没有", "fr": "Aucun"}[qlang], "1", "2"],
    }.get(query, places)
    if query == "last" and index > 2:
        raise ValueError("three codes can only index the initial state plus two moves")
    codes, order = w["codes"], w["choice_order"]
    mapping = dict(zip(codes, order, strict=True))
    text += "\n" + "   ".join(f"{code}: {choices[j]}" for code, j in mapping.items())
    gold = codes[order.index(variant["answers"][query])]
    checksum = hashlib.sha256(text.encode()).hexdigest()
    rid = f"{w['world_id']}-{language}-{qlang}-{template}-{int(visible)}-{query}"
    return {
        "world_id": w["world_id"],
        "render_id": rid,
        "language": language,
        "query_language": qlang,
        "template": template,
        "query": query,
        "visible": visible,
        "text": text,
        "codes": codes,
        "gold": gold,
        "spans": spans,
        "prompt_checksum": checksum,
        "choice_order": order,
        "code_to_index": mapping,
        "event_index": index,
        "query_agent": agent if "query.agent" in spans else None,
        "query_object": obj if "query.item" in spans else None,
    }
