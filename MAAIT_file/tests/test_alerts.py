"""Important incoming messages (BGC wrong-ID reminders, ID reports, fuel, comms edge)."""
import json
from pathlib import Path

from reschu.engine import SimulationEngine
from reschu.scenario import world_from_config
from reschu.types import Perception
from reschu.web import server


def _run(minutes=10, seed=2):
    cfg = json.loads((Path(__file__).parents[1] / "experiments" / "scenario_C.json").read_text())
    w = world_from_config(cfg)
    e = SimulationEngine(w, dt_min=1 / 60, seed=seed)
    st, q = {}, []
    for _ in range(int(minutes * 60)):
        e.tick()
        server._alerts(w, st, q)
    return w, q


def test_all_alerts_are_marked_important():
    _, q = _run(6)
    assert q and all(m["important"] and m["kind"] == "incoming" for m in q)


def test_bgc_repeats_every_30_s_for_a_wrong_label():
    _, q = _run(10)
    by_boat = {}
    for m in q:
        if m["sender"] == "BGC":
            by_boat.setdefault(m["text"].split()[0], []).append(m["mission_min"])
    assert by_boat, "expected at least one wrong label in this run"
    for times in by_boat.values():
        gaps = [round(b - a, 2) for a, b in zip(times, times[1:])]
        assert all(abs(g - 0.5) < 0.02 for g in gaps)


def test_bgc_stops_once_corrected():
    w, _ = _run(3)
    st, q = {}, []
    server._alerts(w, st, q)
    wrong = [b for b in w.boats if b.identified and not b.left_grid
             and not b.eliminated and not b.is_correctly_identified()]
    for b in wrong:
        b.identify()                       # operator fixes it
    q.clear()
    e = SimulationEngine(w, dt_min=1 / 60, seed=9)
    for _ in range(120):
        e.tick()
        server._alerts(w, st, q)
    assert not any(m["sender"] == "BGC" and m["text"].split()[0] in {b.id for b in wrong} for m in q)


def test_comms_edge_every_15_s_and_fuel_levels():
    _, q = _run(10)
    edge = [m["mission_min"] for m in q if "edge of range" in m["text"] and m["sender"] == "USV-3"]
    assert len(edge) >= 3 and all(abs((b - a) - 0.25) < 0.02 for a, b in zip(edge, edge[1:]))
    fuel = [m["text"] for m in q if m["sender"] == "USV-2" and "Fuel" in m["text"]]
    assert any("30%" in t for t in fuel) and any("below 20%" in t for t in fuel)
