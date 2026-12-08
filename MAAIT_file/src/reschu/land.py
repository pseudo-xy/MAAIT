"""Sea and land.

The console draws a real chart (web/static/map.jpg) under the grid. This module
holds the matching sea/land map (data/land_cells.txt, built by
tools/make_land_mask.py) and the helpers that keep boats and USVs on the water:

  * is_land(world, p)          — is this point on land?
  * to_water(world, p)         — the nearest water point (for starts / goals on land)
  * route(world, pos, goal)    — the point to steer at right now so the path to
                                 `goal` goes around land (the goal itself when the
                                 straight line is clear)
  * keep_off_land(world, a, b) — a move from a to b, stopped or slid along the
                                 coast so it never ends on land
  * water_edge_point(...)      — exits / spawns on the map edge that are at sea

Everything is a no-op unless world.land is True, so worlds built without the
chart (unit tests, the old demo scenarios) behave exactly as before.

The land map is the LARGE map's 120 x 75 cells (data/land_cells.txt, built by
tools/make_land_mask.py and hand-editable). Positions are mapped by fraction of
the map, so the same cells also serve the medium (80 x 50) and small (40 x 25)
maps, which have the same 1.6 aspect.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .types import Vec2

_CELLS_PATH = Path(__file__).parent / "data" / "land_cells.txt"

# Maps: "default" is the built-in chart (web/static/map.jpg + data/land_cells.txt).
# Uploaded maps live in MAPS_DIR/<map id>/ as image.jpg + land_cells.txt + meta.json
# (written by the settings page's map editor). A World says which map it uses
# in World.map_id; everything below is cached per map.
import os as _os
import re as _re
DEFAULT_MAP = "default"
MAPS_DIR = Path(_os.environ.get("MAAIT_DATA_DIR", ".")) / "maps"
_MAP_ID_RE = _re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


def valid_map_id(map_id) -> bool:
    return isinstance(map_id, str) and bool(_MAP_ID_RE.match(map_id))


def map_dir(map_id: str) -> Path | None:
    """Folder of an uploaded map, or None for the default / an unknown id."""
    if map_id == DEFAULT_MAP or not valid_map_id(map_id):
        return None
    d = MAPS_DIR / map_id
    return d if (d / "land_cells.txt").exists() else None


def _mid(world_or_id) -> str:
    m = world_or_id if isinstance(world_or_id, str) else getattr(world_or_id, "map_id", None)
    return m if (m and (m == DEFAULT_MAP or map_dir(m) is not None)) else DEFAULT_MAP

# Boats and USVs are drawn bigger than one cell, so they keep this many cells
# clear of the coast (BUFFER: never closer; ROUTE_BUFFER: paths are planned
# this far off, where the sea allows).
BUFFER = 1
ROUTE_BUFFER = 2


def _grow(a: np.ndarray, n: int) -> np.ndarray:
    """Grow True cells by n cells in every direction (8-connected)."""
    out = a.copy()
    for _ in range(n):
        g = out.copy()
        g[1:, :] |= out[:-1, :]; g[:-1, :] |= out[1:, :]
        g[:, 1:] |= out[:, :-1]; g[:, :-1] |= out[:, 1:]
        g[1:, 1:] |= out[:-1, :-1]; g[:-1, :-1] |= out[1:, 1:]
        g[1:, :-1] |= out[:-1, 1:]; g[:-1, 1:] |= out[1:, :-1]
        out = g
    return out


@lru_cache(maxsize=16)
def land_cells(map_id: str = DEFAULT_MAP) -> np.ndarray:
    """The land cells of a map on the large (120 x 75) grid, row 0 = top:
    True = land. Read from its land_cells.txt ('#' land, '.' sea)."""
    d = map_dir(map_id)
    path = (d / "land_cells.txt") if d else _CELLS_PATH
    rows = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    return np.array([[ch == "#" for ch in ln] for ln in rows], dtype=bool)


@lru_cache(maxsize=16)
def _mask(m: str = DEFAULT_MAP) -> np.ndarray:
    """Where nothing may be: land plus a BUFFER-cell strip of coast."""
    return _grow(land_cells(m), BUFFER)


@lru_cache(maxsize=16)
def _navigable(m: str = DEFAULT_MAP) -> np.ndarray:
    """Water used for route planning: kept ROUTE_BUFFER cells off the land."""
    nav = ~_grow(land_cells(m), ROUTE_BUFFER)
    if not nav.any():                 # very little sea: fall back to the plain sea
        nav = ~_mask(m)
    return nav


@lru_cache(maxsize=32)
def _nearest_cell(kind: str, m: str = DEFAULT_MAP) -> tuple[np.ndarray, np.ndarray]:
    """For every cell, the row/col of the nearest water ('water') or navigable
    ('nav') cell."""
    from scipy.ndimage import distance_transform_edt
    ok = ~_mask(m) if kind == "water" else _navigable(m)
    _, (ri, ci) = distance_transform_edt(~ok, return_indices=True)
    return ri, ci


@lru_cache(maxsize=16)
def _graph(m: str = DEFAULT_MAP):
    """8-connected graph over navigable cells (edge weight = step length)."""
    from scipy.sparse import coo_matrix
    nav = _navigable(m)
    H, W = nav.shape
    idx = np.arange(H * W).reshape(H, W)
    rows, cols, wts = [], [], []
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        a = nav[r0:r1, c0:c1] & nav[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        if dr and dc:   # no diagonal corner-cutting past land
            a &= nav[r0 + dr:r1 + dr, c0:c1] & nav[r0:r1, c0 + dc:c1 + dc]
        src = idx[r0:r1, c0:c1][a]
        dst = idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc][a]
        w = math.sqrt(dr * dr + dc * dc)
        rows += [src, dst]; cols += [dst, src]; wts += [np.full(src.size, w)] * 2
    n = H * W
    return coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsr()


_FIELDS: "OrderedDict[tuple, np.ndarray]" = OrderedDict()


def _distance_field(goal_idx: int, m: str = DEFAULT_MAP) -> np.ndarray:
    """Path distance from every cell to the goal cell (cached per map + goal)."""
    key = (m, goal_idx)
    f = _FIELDS.get(key)
    if f is None:
        from scipy.sparse.csgraph import dijkstra
        f = dijkstra(_graph(m), directed=False, indices=goal_idx)
        _FIELDS[key] = f
        if len(_FIELDS) > 256:
            _FIELDS.popitem(last=False)
    else:
        _FIELDS.move_to_end(key)
    return f


def forget(map_id: str | None = None) -> None:
    """Drop cached land data (after a map's land cells were saved again)."""
    for fn in (land_cells, _mask, _navigable, _nearest_cell, _graph, _edge_water_cells):
        fn.cache_clear()
    _FIELDS.clear()
    _WAYPOINTS.clear()


# ---------------------------------------------------------------- coordinates
def _to_cell(world, p: Vec2) -> tuple[int, int]:
    H, W = _mask(_mid(world)).shape
    c = int(p.x / world.grid.width * W)
    r = int((world.grid.height - p.y) / world.grid.height * H)
    return min(H - 1, max(0, r)), min(W - 1, max(0, c))


def _cell_centre(world, r: int, c: int) -> Vec2:
    H, W = _mask(_mid(world)).shape
    return Vec2(x=(c + 0.5) / W * world.grid.width,
                y=world.grid.height - (r + 0.5) / H * world.grid.height)


class MapView:
    """The map an agent may know (size + sea/land) — no boats, no truth.
    Lets truth-free agents, which never see the World, route by sea."""

    class _G:
        def __init__(self, w, h):
            self.width, self.height = w, h

    def __init__(self, width: float, height: float, land: bool = True,
                 map_id: str = DEFAULT_MAP):
        self.grid = MapView._G(width, height)
        self.land = land
        self.map_id = map_id


def enabled(world) -> bool:
    return bool(getattr(world, "land", False))


def is_land(world, p: Vec2) -> bool:
    if not enabled(world):
        return False
    r, c = _to_cell(world, p)
    return bool(_mask(_mid(world))[r, c])


def to_water(world, p: Vec2) -> Vec2:
    """p itself if it is at sea, else the centre of the nearest water cell."""
    if not is_land(world, p):
        return p
    r, c = _to_cell(world, p)
    ri, ci = _nearest_cell("nav", _mid(world))
    return _cell_centre(world, int(ri[r, c]), int(ci[r, c]))


def _clear(world, a: Vec2, b: Vec2) -> bool:
    """True if the straight line a -> b crosses no land."""
    mask = _mask(_mid(world))
    H, W = mask.shape
    ax, ay = a.x / world.grid.width * W, (world.grid.height - a.y) / world.grid.height * H
    bx, by = b.x / world.grid.width * W, (world.grid.height - b.y) / world.grid.height * H
    n = int(max(abs(bx - ax), abs(by - ay)) * 2) + 2
    xs = np.clip(np.linspace(ax, bx, n).astype(int), 0, W - 1)
    ys = np.clip(np.linspace(ay, by, n).astype(int), 0, H - 1)
    return not mask[ys, xs].any()


_WAYPOINTS: "OrderedDict[tuple, tuple[int, int] | None]" = OrderedDict()


def route(world, pos: Vec2, goal: Vec2) -> Vec2:
    """Where to steer now to reach `goal` by sea. Returns `goal` (moved off land
    if needed) when the straight line is clear, else the furthest point along
    the shortest sea path that can be reached in a straight line."""
    if not enabled(world):
        return goal
    goal = to_water(world, goal)
    if _clear(world, pos, goal):
        return goal
    m = _mid(world)
    nav = _navigable(m)
    H, W = nav.shape
    ri, ci = _nearest_cell("nav", m)
    gr, gc = _to_cell(world, goal)
    gr, gc = int(ri[gr, gc]), int(ci[gr, gc])
    sr, sc = _to_cell(world, pos)
    key = (m, world.grid.width, sr, sc, gr, gc)
    if key in _WAYPOINTS:
        _WAYPOINTS.move_to_end(key)
        wp = _WAYPOINTS[key]
        return goal if wp is None else _cell_centre(world, *wp)

    # plan from the nearest open-water cell (we may be right by the coast) but
    # steer from where we really are: the furthest path cell in plain sight
    pr, pc = (sr, sc) if nav[sr, sc] else (int(ri[sr, sc]), int(ci[sr, sc]))
    field = _distance_field(gr * W + gc, m)
    if not np.isfinite(field[pr * W + pc]):
        wp = None                        # unreachable by sea: aim straight
    else:
        path, r, c = [(pr, pc)], pr, pc
        for _ in range(400):
            if (r, c) == (gr, gc):
                break
            best, bd = None, field[r * W + c]
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if (dr or dc) and 0 <= rr < H and 0 <= cc < W:
                        d = field[rr * W + cc]
                        if d < bd:
                            best, bd = (rr, cc), d
            if best is None:
                break
            r, c = best
            path.append(best)
        wp = (pr, pc)
        for cell in path[1:]:
            if _clear(world, pos, _cell_centre(world, *cell)):
                wp = cell
            else:
                break
    _WAYPOINTS[key] = wp
    if len(_WAYPOINTS) > 8192:
        _WAYPOINTS.popitem(last=False)
    return goal if wp is None else _cell_centre(world, *wp)


def keep_off_land(world, old: Vec2, new: Vec2) -> Vec2:
    """`new`, unless it is on land: then slide along the coast (keep one axis
    of the move) or, failing that, stay at `old`."""
    if not is_land(world, new):
        return new
    for cand in (Vec2(x=new.x, y=old.y), Vec2(x=old.x, y=new.y)):
        if not is_land(world, cand):
            return cand
    return old if not is_land(world, old) else to_water(world, old)


# ------------------------------------------------------------------ map edge
@lru_cache(maxsize=16)
def _edge_water_cells(m: str = DEFAULT_MAP) -> list[tuple[int, int]]:
    """Edge cells for exits and spawns: open sea off the coast if the map has
    any on its edge, else any sea on the edge, else any edge cell at all."""
    for land in (~_navigable(m), _mask(m), land_cells(m), None):
        H, W = (land.shape if land is not None else _mask(m).shape)
        cells = set()
        for c in range(W):
            for r in (0, H - 1):
                if land is None or not land[r, c]:
                    cells.add((r, c))
        for r in range(H):
            for c in (0, W - 1):
                if land is None or not land[r, c]:
                    cells.add((r, c))
        if cells:
            return sorted(cells)
    return [(0, 0)]


def _edge_point(world, r: int, c: int) -> Vec2:
    """The point on the map boundary for an edge cell."""
    H, W = _mask(_mid(world)).shape
    p = _cell_centre(world, r, c)
    if c == 0:
        return Vec2(x=0.0, y=p.y)
    if c == W - 1:
        return Vec2(x=world.grid.width, y=p.y)
    if r == 0:
        return Vec2(x=p.x, y=world.grid.height)
    return Vec2(x=p.x, y=0.0)


def water_edge_point(world, near: Vec2) -> Vec2:
    """The point on the map edge, at sea, closest to `near`."""
    cells = _edge_water_cells(_mid(world))
    pts = [_edge_point(world, r, c) for r, c in cells]
    return min(pts, key=lambda q: q.distance_to(near))


def random_water_edge_point(world, rng, far_from: Vec2 | None = None) -> Vec2:
    """A random sea point on the map edge; with `far_from`, one at least half the
    map away from it (for a friendly's exit)."""
    pts = [_edge_point(world, r, c) for r, c in _edge_water_cells(_mid(world))]
    if far_from is not None:
        span = 0.5 * (world.grid.width + world.grid.height) / 2
        far = [q for q in pts if q.distance_to(far_from) >= span]
        pts = far or pts
    return rng.choice(pts)


def land_labels(cols: int = 40, rows: int = 25, map_id: str = DEFAULT_MAP) -> list[str]:
    """Map labels (A1 = top-left, 40 x 25 reference grid) where at least half of
    the label's block is land — the settings page warns about starts/exits
    there. (Any start or exit on land or in the coast strip is moved to the
    nearest open sea; near the coast that is only a cell or two.)"""
    blocked = land_cells(_mid(map_id)).astype(float)
    H, W = blocked.shape
    out = []
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXY"
    for r in range(rows):
        r0, r1 = int(r * H / rows), int((r + 1) * H / rows)
        for c in range(cols):
            c0, c1 = int(c * W / cols), int((c + 1) * W / cols)
            if blocked[r0:r1, c0:c1].mean() >= 0.5:
                out.append(f"{letters[r]}{c + 1}")
    return out
