"""Fuel: 6% per mission minute; at 0% a USV is dead in the water."""
from reschu.engine import FUEL_PER_TICK_PCT, SimulationEngine
from reschu.scenario import world_from_config


def _world(fuel):
    cfg = {"grid": {"width": 120, "height": 75}, "mission_minutes": 10,
           "usvs": [{"start": "M14", "mode": "manual", "fuel_start": 100},
                    {"start": "K8", "mode": "greedy", "fuel_start": fuel}],
           "boats": [{"true_class": "civilian", "behavior": "civilian", "start": "K12"},
                     {"true_class": "enemy", "behavior": "standoff", "tier": "low", "start": "D10"}]}
    return world_from_config(cfg)


def test_rate_is_six_percent_per_minute():
    assert abs(FUEL_PER_TICK_PCT * 60 - 6.0) < 1e-9


def test_usv_at_zero_fuel_stops_and_drops_its_work():
    w = _world(1.0)                                   # runs dry after 10 ticks
    e = SimulationEngine(w, dt_min=1 / 60, seed=1)
    u = w.usvs[1]
    for _ in range(9):
        e.tick()
    assert not u.out_of_fuel
    for _ in range(3):
        e.tick()
    assert u.out_of_fuel and u.fuel_pct == 0.0 and u.out_of_fuel_min is not None
    pos = u.position
    ids_before = {b.id for b in w.boats if b.identified}
    for _ in range(300):
        e.tick()
    assert u.position == pos                          # never moves again
    assert u.assigned_target_id is None and u.circling_since_min is None
    assert u.rtb_blocked_reason() == "out of fuel"
    # it identifies nothing more by itself (any new IDs came from someone else)
    for b in w.boats:
        if b.identified and b.id not in ids_before:
            assert getattr(b, "identified_by", None) != u.id


def test_full_tank_lasts_the_mission():
    w = _world(100.0)
    e = SimulationEngine(w, dt_min=1 / 60, seed=1)
    for _ in range(600):
        e.tick()
    assert not w.usvs[1].out_of_fuel and abs(w.usvs[1].fuel_pct - 40.0) < 0.5
