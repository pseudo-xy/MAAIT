"""Uploaded maps: a scenario can name a map stored under MAPS_DIR."""
from reschu import land
from reschu.engine import SimulationEngine
from reschu.scenario import world_from_config
from reschu.types import Vec2
from test_land import _cfg


def _write_map(tmp_path, monkeypatch, map_id="test-map"):
    # a map whose right half (columns 60+) is land, left half sea
    monkeypatch.setattr(land, "MAPS_DIR", tmp_path)
    d = tmp_path / map_id
    d.mkdir()
    rows = ["." * 60 + "#" * 60 for _ in range(75)]
    (d / "land_cells.txt").write_text("\n".join(rows) + "\n")
    land.forget()
    return map_id


def test_scenario_uses_uploaded_map(tmp_path, monkeypatch):
    mid = _write_map(tmp_path, monkeypatch)
    cfg = _cfg(map=mid)
    for u in cfg["usvs"]:
        u["start"] = "M10"
    for b in cfg["boats"]:
        b["start"] = "M10"
        b.pop("exit", None)
    w = world_from_config(cfg)
    assert w.map_id == mid
    assert land.is_land(w, Vec2(x=110, y=40))          # right half is land here
    assert not land.is_land(w, Vec2(x=20, y=40))
    assert land.is_land(w, Vec2(x=110, y=70))          # land on the built-in chart too
    e = SimulationEngine(w, dt_min=1 / 60, seed=5)
    for _ in range(600):
        e.tick()
        for x in [*w.boats, *w.usvs]:
            if not getattr(x, "left_grid", False):
                assert not land.is_land(w, x.position), x.id
    land.forget()


def test_unknown_map_falls_back_to_builtin(tmp_path, monkeypatch):
    monkeypatch.setattr(land, "MAPS_DIR", tmp_path)
    land.forget()
    w = world_from_config(_cfg(map="no-such-map"))
    assert w.map_id == land.DEFAULT_MAP
    assert not land.valid_map_id("../etc")
    assert land.map_dir("../etc") is None
    land.forget()
