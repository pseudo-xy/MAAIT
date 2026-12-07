"""Operator ⇄ USV messaging for the message box.

Two streams:
  * INCOMING — auto-generated status reports from the USVs, flowing continuously
    (each USV periodically reports its real state: fuel, comms, what it's doing).
  * OUTGOING replies — when the operator sends a message to a USV (or ALL),
    the addressed USV(s) reply based on their current state.

Messages are plain dicts so they serialise straight to JSON for the websocket:
    {id, sender, mission_min, text}
`sender` is a USV id ("USV-1"), "Operator", "Agent", or "BGC".
"""
from __future__ import annotations

import itertools
import random

# monotonically increasing message id so the client can de-dupe / order
_id_counter = itertools.count(1)


def _next_id() -> int:
    return next(_id_counter)


def _usv_status_phrase(usv, world) -> str:
    """A short status line describing what a USV is doing right now, truthfully
    from its live state (no ground truth about boats — only what it perceives)."""
    fuel = int(round(usv.fuel_pct))
    comms = {"in_range": "comms strong",
             "near_edge": "comms near edge",
             "out_of_range": "comms lost"}.get(usv.comms_state, "comms ok")

    if usv.left_grid:
        return "Returned to base, offline."
    if usv.out_of_fuel:
        return "Out of fuel. Dead in the water, unable to move or identify."
    if usv.rtb:
        return f"Returning to base. Fuel {fuel}%."

    # what is it doing?
    if usv.circling_since_min is not None:
        doing = "Circling a hostile contact"
    elif usv.assigned_target_id is not None:
        b = world.boat(usv.assigned_target_id)
        if b is not None and b.identified and b.perceived_class in ("friendly", "civilian"):
            doing = f"Escorting a {getattr(b.perceived_class, 'value', b.perceived_class)} contact"
        elif b is not None:
            doing = "Moving to investigate a contact"
        else:
            doing = "On patrol"
    else:
        doing = "On patrol, no contacts"

    return f"{doing}. Fuel {fuel}%, {comms}."


def make_incoming(usv, world) -> dict:
    """One auto status report from a USV, reflecting its live state."""
    return {
        "id": _next_id(),
        "sender": usv.id,
        "mission_min": round(world.mission_time_min, 2),
        "kind": "incoming",
        "text": _usv_status_phrase(usv, world),
    }


def alert(sender: str, text: str, world, key: str | None = None) -> dict:
    """An important incoming message: the console makes its sender's button in
    the message box blink until the operator clicks it. `key` names the alert:
    a repeat with the same key (BGC's 30 s reminder about the same wrong label,
    the 15 s comms-edge reminder) does not make the button blink again once the
    operator has clicked it; a new key does."""
    mid = _next_id()
    return {
        "id": mid,
        "sender": sender,
        "mission_min": round(world.mission_time_min, 2),
        "kind": "incoming",
        "important": True,
        "key": key or f"msg-{mid}",
        "text": text,
    }


def operator_message(text: str, to: str, world, reply_to: dict | None = None) -> dict:
    """Record the operator's outgoing message (shown in the thread). `reply_to`
    is the incoming message being answered ({id, sender, text}), if any."""
    m = {
        "id": _next_id(),
        "sender": "Operator",
        "kind": "thread",
        "to": to,
        "mission_min": round(world.mission_time_min, 2),
        "text": text,
    }
    if reply_to:
        m["reply_to"] = {"id": reply_to.get("id"),
                         "sender": str(reply_to.get("sender", ""))[:20],
                         "text": str(reply_to.get("text", ""))[:200]}
    return m


# What the operator can ask about. Each topic is matched by keywords in the
# message; the reply answers only the topics asked. A general question
# ("status?", "report", anything unrecognised) gets the full status line.
_TOPICS = [
    ("status",   ("status", "report", "sitrep", "update", r"how are you\b",
                  "everything", "overview", "summary")),
    ("activity", ("doing", "task", "activity", "busy", "working", "up to")),
    ("target",   ("target", "contact", "boat", "assigned", "tracking",
                  "investigat", "escort", "circl")),
    ("position", ("where", "position", "location", "located", "grid",
                  "coordinates")),
    ("heading",  ("heading", "direction", "bearing")),
    ("speed",    ("speed", "knots", "knot", "fast", "slow")),
    ("fuel",     ("fuel", "gas", "battery", "endurance")),
    ("comms",    (r"comms?\b", "signal", "link", "communication",
                  "connection", "reception")),
    ("rtb",      ("rtb", "return", r"base\b", r"home\b")),
]


def _asked_topics(prompt: str) -> list[str]:
    import re
    t = (prompt or "").lower()
    # keys match at the start of a word ("investigat" covers investigating)
    return [name for name, keys in _TOPICS
            if any(re.search(r"\b" + k, t) for k in keys)]


def _grid_ref(pos, world) -> str:
    """The A1-style map label (40 x 25 reference grid) for a real position."""
    g = world.grid
    k = max(1, round(g.width / 40))
    col = min(39, max(0, int(pos.x // k)))
    row = min(24, max(0, int((g.height - pos.y) // k)))
    return f"{'ABCDEFGHIJKLMNOPQRSTUVWXY'[row]}{col + 1}"


def _compass(h) -> str:
    import math
    ang = (math.degrees(math.atan2(h.x, h.y)) + 360) % 360   # 0 = north (up)
    names = ["north", "northeast", "east", "southeast",
             "south", "southwest", "west", "northwest"]
    return names[int((ang + 22.5) // 45) % 8]


def _topic_answer(topic: str, usv, world) -> str:
    fuel = int(round(usv.fuel_pct))
    if topic == "fuel":
        low = " Fuel is low." if fuel < 20 else ""
        return f"Fuel {fuel}%.{low}"
    if topic == "comms":
        return {"in_range": "Comms strong.",
                "near_edge": "Comms near the edge of range.",
                "out_of_range": "Comms lost."}.get(
            getattr(usv.comms_state, "value", usv.comms_state), "Comms OK.")
    if topic == "position":
        return f"At grid {_grid_ref(usv.position, world)}."
    if topic == "heading":
        if usv.stationary:
            return "Holding position."
        return f"Heading {_compass(usv.heading)}."
    if topic == "speed":
        if usv.stationary:
            return "Stationary."
        return f"Speed {usv.effective_speed_knots():.0f} knots."
    if topic == "rtb":
        return "Returning to base." if usv.rtb else "Not returning to base."
    if topic == "target":
        if usv.assigned_target_id is None:
            return "No contact assigned."
        b = world.boat(usv.assigned_target_id)
        if b is None:
            return "No contact assigned."
        label = (getattr(b.perceived_class, "value", b.perceived_class)
                 if b.identified else "unknown")
        if usv.circling_since_min is not None:
            return f"Circling {b.id} ({label})."
        if b.identified and label in ("friendly", "civilian"):
            return f"Escorting {b.id} ({label})."
        return f"Moving to investigate {b.id} ({label})."
    if topic == "activity":
        # the first sentence of the status line is what it is doing
        return _usv_status_phrase(usv, world).split(". ")[0].rstrip(".") + "."
    return _usv_status_phrase(usv, world)


def _reply_phrase(usv, world, prompt: str, rng: random.Random) -> str:
    """A USV's reply to an operator message: the full status for a general
    question, otherwise only what was asked (no opener such as 'Roger')."""
    if usv.left_grid or usv.out_of_fuel:
        return _usv_status_phrase(usv, world)
    # "fuel status" asks about fuel; "status" alone asks for everything
    topics = [t for t in _asked_topics(prompt) if t != "status"]
    if not topics:
        return _usv_status_phrase(usv, world)
    return " ".join(_topic_answer(t, usv, world) for t in topics)


def replies_to(text: str, to: str, world, rng: random.Random) -> list[dict]:
    """Replies triggered by an operator message. `to` is a USV id, 'ALL' (every USV that can be reached;
    the old name 'ALL USV' also works),
    'Agent', or 'BGC'. Only USVs reply for now."""
    out: list[dict] = []
    def reachable(u):
        # a USV sent home (RTB) is off the net, as is one out of comms or fuel
        return (u is not None and not u.left_grid and not u.rtb and not u.out_of_fuel
                and u.comms_state.value != "out_of_range")
    if to in ("ALL", "ALL USV"):
        targets = [u for u in world.usvs if reachable(u)]
    elif to in ("Agent", "BGC"):
        # not wired to real AI/BGC yet — send a simple placeholder ack so the
        # channel works and the operator sees a response.
        ack = ("Agent online. Monitoring all tracks."
               if to == "Agent" else "BGC copy. Standing by.")
        return [{
            "id": _next_id(),
            "kind": "thread",
            "sender": to,
            "mission_min": round(world.mission_time_min, 2),
            "text": ack,
        }]
    else:
        u = world.usv(to)
        targets = [u] if reachable(u) else []

    for u in targets:
        out.append({
            "id": _next_id(),
            "kind": "thread",
            "sender": u.id,
            "mission_min": round(world.mission_time_min, 2),
            "text": _reply_phrase(u, world, text, rng),
        })
    return out
