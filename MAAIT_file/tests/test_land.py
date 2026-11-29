"""Sea and land from the console's chart (reschu/land.py)."""
from reschu import land
from reschu.engine import SimulationEngine
from reschu.scenario import world_from_config
from reschu.usv_movement import move_towards
from reschu.types import Vec2


def _cfg(**over):
    cfg = {
        "grid": {"width": 120, "height": 75}, "mission_minutes": 10,
        "usvs": [{"start": "M14", "mode": "manual"}, {"start": "L28", "mode": "mdp"},
                 {"start": "Q32", "mode": "mdp"}, {"start": "K35", "mode": "greedy"}],
        "boats": [
            {"true_class": "enemy", "behavior": "standoff", "tier": "low", "start": "D13"},
            {"true_class": "friendly", "behavior": "friendly", "start": "P3", "exit": "A11"},
            {"true_class": "civilian", "behavior": "civilian", "start": "I17"},
            {"true_class": "enemy", "behavior": "aggressive", "start": "M36"},
            {"true_class": "civilian", "behavior": "civilian", "start": "J31"},
        ],
    }
    cfg.update(over)
    return cfg


def test_land_is_on_by_default_and_can_be_turned_off():
    assert world_from_config(_cfg()).land is True
    assert world_from_config(_cfg(land=False)).land is False


def test_known_land_and_sea_points():
    w = world_from_config(_cfg())
    assert land.is_land(w, Vec2(x=110, y=70))       # top-right: mainland
    assert land.is_land(w, Vec2(x=70, y=5))         # bottom-middle: peninsula
    assert not land.is_land(w, Vec2(x=20, y=40))    # open sea on the left


def test_starts_and_exits_on_land_move_to_sea():
    cfg = _cfg()
    cfg["usvs"][0]["start"] = "H34"                 # on land
    cfg["boats"][1]["exit"] = "A22"                 # land on the top edge
    w = world_from_config(cfg)
    assert not land.is_land(w, w.usvs[0].position)
    ep = w.boats[1].exit_point
    assert not land.is_land(w, ep)
    assert ep.x in (0.0, 120.0) or ep.y in (0.0, 75.0)


def test_usv_goes_around_the_headland_not_over_it():
    w = world_from_config(_cfg())
    u = w.usvs[0]
    u.position = Vec2(x=55, y=30)                   # west of the headland
    goal = Vec2(x=90, y=30)                         # east of it
    for _ in range(4000):
        u.position = move_towards(u, goal, w, 1 / 60)
        assert not land.is_land(w, u.position)
        if u.position.distance_to(goal) < 0.5:
            break
    assert u.position.distance_to(goal) < 0.5


def test_nothing_ends_a_tick_on_land():
    w = world_from_config(_cfg())
    e = SimulationEngine(w, dt_min=1 / 60, seed=5)
    for _ in range(900):
        e.tick()
        for x in [*w.boats, *w.usvs]:
            if not getattr(x, "left_grid", False):
                assert not land.is_land(w, x.position), x.id


def test_land_labels_cover_the_mainland():
    labs = set(land.land_labels())
    assert "A40" in labs and "Y20" in labs          # mainland, peninsula
    assert "M5" not in labs                         # open sea
