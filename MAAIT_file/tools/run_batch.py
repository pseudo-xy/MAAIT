"""Run MAAIT missions many times without the web console and compare outcomes.

Each run plays a full mission with the AI teammates only. USV-1 (the
participant's manual USV) is held still, since no one is driving it. Every
run uses a different random seed; the same seeds are used for every scenario,
so differences between scenarios are not just luck of the draw.

Examples (from the MAAIT_file folder):

    # Scenario C vs D, each with all-MDP and all-Greedy teammates, 100 runs each
    python tools/run_batch.py experiments/scenario_C.json experiments/scenario_D.json --ai mdp greedy --runs 100

    # Practice 1 vs Practice 2 as written (their USVs already mix MDP and Greedy)
    python tools/run_batch.py experiments/practice_1.json experiments/practice_2.json --runs 60

    # also save every single run to a CSV
    python tools/run_batch.py experiments/scenario_C.json --ai mdp --runs 20 --csv runs.csv

Options:
    --ai MODE [MODE ...]  give every AI USV (all except USV-1) this mode for the
                          run: mdp, greedy or llm. Leave out to use each USV's
                          mode from the file.
    --runs N              runs per scenario and mode (default 100)
    --first-seed N        first random seed (default 3000)
    --workers N           CPU cores to use (default: all)
    --csv FILE            also write one row per run

Measures (averages per mission, with the standard error in brackets):
    identified      contacts identified, of the boats present at the start
    enemies_out     enemies removed by circling
    friendlies_out  friendlies that left the map
    usvs_lost       USVs lost to aggressive boats
    usvs_no_fuel    USVs that ran out of fuel (dead in the water)
    id_time_min     average time to identify a boat (an unidentified boat
                    counts as the full mission length)
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import statistics as st
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reschu.engine import SimulationEngine  # noqa: E402
from reschu.scenario import world_from_config  # noqa: E402

MEASURES = ["identified", "enemies_out", "friendlies_out", "usvs_lost", "usvs_no_fuel", "id_time_min"]
DT_MIN = 1.0 / 60.0  # one simulated second per step, as in the console


def with_ai(cfg: dict, ai: str | None) -> dict:
    """Copy of the config with every AI USV (all but USV-1) set to `ai`."""
    cfg = copy.deepcopy(cfg)
    if ai:
        for u in cfg.get("usvs", [])[1:]:
            u["mode"] = ai
            u["modes"] = [ai]
            for block in u.get("timeline") or []:
                block["mode"] = ai
    return cfg


def one_run(job: tuple) -> dict:
    name, ai, cfg, seed = job
    cfg = dict(cfg)
    cfg["placement_seed"] = 1000 + seed
    world = world_from_config(cfg)
    world.usvs[0].stationary = True          # nobody drives the manual USV
    eng = SimulationEngine(world, dt_min=DT_MIN, seed=seed)
    minutes = float(cfg.get("mission_minutes", 10.0))
    start_boats = [b.id for b in world.boats]
    n_usvs = len(world.usvs)
    first_id: dict[str, float] = {}
    for _ in range(int(round(minutes / DT_MIN))):
        eng.tick()
        for b in world.boats:
            if b.identified and b.id not in first_id:
                first_id[b.id] = world.mission_time_min
    boats = {b.id: b for b in world.boats}
    orig = [boats[i] for i in start_boats if i in boats]
    return {
        "scenario": name, "ai": ai or "as in file", "seed": seed,
        "identified": sum(1 for b in orig if b.identified),
        "enemies_out": sum(1 for b in orig if b.eliminated),
        "friendlies_out": sum(1 for b in orig if b.true_class.value == "friendly"
                              and b.left_grid and not b.eliminated),
        "usvs_lost": sum(1 for u in world.usvs if u.eliminated) + (n_usvs - len(world.usvs)),
        "usvs_no_fuel": sum(1 for u in world.usvs if u.out_of_fuel),
        "id_time_min": st.mean(first_id.get(i, minutes) for i in start_boats),
    }


LABELS = {
    "identified": "Contacts identified (of 8)",
    "enemies_out": "Enemies removed",
    "friendlies_out": "Friendlies that left the map",
    "usvs_lost": "USVs lost",
    "usvs_no_fuel": "USVs out of fuel",
    "id_time_min": "Time to identify a boat (min)",
}


def _mean_se(vals):
    m = st.mean(vals)
    se = st.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0.0
    return m, se


def report(rows: list, runs: int) -> None:
    """One small table per teammate mode: a row per measure, a column per
    scenario. With exactly two scenarios it adds the difference and says
    whether it is bigger than chance (more than 2 standard errors)."""
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    ais = list(dict.fromkeys(r["ai"] for r in rows))
    two = len(scenarios) == 2
    lw = max(len(v) for v in LABELS.values()) + 2
    cw = max(14, *(len(n) + 2 for n in scenarios))
    for ai in ais:
        title = f"Teammates: {ai}   ({runs} runs per scenario; average per mission, ± standard error)"
        head = f"{'':<{lw}}" + "".join(f"{n:>{cw}}" for n in scenarios)
        if two:
            head += f"{'difference':>14}  real?"
        print(title)
        print("=" * len(head))
        print(head)
        print("-" * len(head))
        for m in MEASURES:
            stats = [_mean_se([r[m] for r in rows if r["ai"] == ai and r["scenario"] == n])
                     for n in scenarios]
            line = f"{LABELS[m]:<{lw}}" + "".join(f"{f'{mu:.2f} ± {se:.2f}':>{cw}}" for mu, se in stats)
            if two:
                (m1, s1), (m2, s2) = stats
                diff, se_d = m2 - m1, (s1 ** 2 + s2 ** 2) ** 0.5
                real = "YES" if se_d > 0 and abs(diff) > 2 * se_d else "no"
                line += f"{diff:>+14.2f}  {real}"
            print(line)
        print()
    if two:
        print(f"difference = {scenarios[1]} minus {scenarios[0]}. "
              "'YES' means it is more than twice its standard error, so probably not chance.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="scenario files (JSON, as saved from Settings)")
    ap.add_argument("--ai", nargs="*", default=[None])
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--csv")
    a = ap.parse_args()

    ais = a.ai or [None]
    jobs = []
    for path in a.configs:
        cfg = json.loads(Path(path).read_text())
        name = Path(path).stem
        for ai in ais:
            c = with_ai(cfg, ai)
            jobs += [(name, ai, c, s) for s in range(a.first_seed, a.first_seed + a.runs)]

    print(f"Running {len(jobs)} missions on {a.workers} cores ...", flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one_run, jobs, chunksize=2), 1):
            rows.append(r)
            bar = "#" * (30 * i // len(jobs))
            print(f"\r  [{bar:<30}] {i}/{len(jobs)}", end="", flush=True)
    print("\n")
    report(rows, a.runs)

    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["scenario", "ai", "seed", *MEASURES])
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: (r["scenario"], r["ai"], r["seed"])))
        print(f"every run written to {a.csv}")


if __name__ == "__main__":
    main()
