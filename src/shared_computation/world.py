"""Location and belief replay. Moves are indexed from 1, initial knowledge from 0."""


def replay(initial, events):
    if len(initial) != 2 or not all(i in range(3) for i in initial):
        raise ValueError("two initial locations required")
    if not 1 <= len(events) <= 4:
        raise ValueError("expected 1–4 moves")
    state = list(initial)
    beliefs = [state.copy(), state.copy()]
    last = [[0, 0], [0, 0]]

    def snapshot(visibility):
        return {
            "W": state.copy(),
            "B": [v.copy() for v in beliefs],
            "V": visibility,
            "last": [v.copy() for v in last],
        }

    history = [snapshot([True, True])]
    for t, e in enumerate(events, 1):
        m, o, d = e["mover"], e["object"], e["destination"]
        if (
            m not in (0, 1)
            or o not in (0, 1)
            or d not in range(3)
            or type(e["visible"]) is not bool
        ):
            raise ValueError("invalid event")
        if state[o] == d:
            raise ValueError("move must change location")
        state[o] = d
        visibility = [m == a or e["visible"] for a in range(2)]
        for a in range(2):
            if visibility[a]:
                beliefs[a][o] = d
                last[a][o] = t
        history.append(snapshot(visibility))
    return history


def intervene(initial, events, index, **edits):
    """Edit a 1-based event and replay. visible denotes nonmover visibility."""
    if index not in range(1, len(events) + 1) or set(edits) - {
        "visible",
        "mover",
        "object",
        "destination",
    }:
        raise ValueError("invalid intervention")
    changed = [dict(e) for e in events]
    changed[index - 1].update(edits)
    return replay(initial, changed)


def answers(history, events):
    """Query indices for the final event, in abstract role coordinates."""
    e = events[-1]
    m, o = e["mover"], e["object"]
    s = history[-1]
    return {
        "observer": s["B"][1 - m][o],
        "mover": s["B"][m][o],
        "physical": s["W"][o],
        "unrelated": s["B"][1 - m][1 - o],
        "role": 1 - m,
        "visibility": int(not s["V"][1 - m]),
        "object": o,
        "actor": m,
        "last": s["last"][1 - m][o],
    }


def alternatives(initial, events, agent, obj):
    """Contrast last observed with recency and an unbound 'any seen' cue."""
    s = replay(initial, events)[-1]
    return {
        "observed": s["B"][agent][obj],
        "recency": s["W"][obj],
        "global_visibility": s["W"][obj]
        if any(e["visible"] for e in events)
        else initial[obj],
    }
