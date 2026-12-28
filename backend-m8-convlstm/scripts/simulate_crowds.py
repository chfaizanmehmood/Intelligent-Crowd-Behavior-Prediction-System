"""SYNTHETIC crowds: people arrive in a space and leave through a gate; sometimes more arrive than the gate can pass.

Uses JuPedSim (free pedestrian simulator, LGPL). Saves the position of everybody 5 times per second. No video is made.
  D:\\ICBPS\\tmp\\posterenv\\Scripts\\python.exe backend-m8-convlstm\\scripts\\simulate_crowds.py --runs 60 --out data\\simulated
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jupedsim as jps
import numpy as np
from shapely import Point, Polygon
from shapely.ops import unary_union

DT, SAVE_EVERY = 0.05, 4      # simulated seconds per iteration; save each 0.2 s
MAX_PEOPLE = 260


def scenario(rng):
    """Random size, gate and arrival pattern. 'plan' lists (start second, people per second)."""
    length, width = rng.uniform(14, 26), rng.uniform(8, 15)
    door = rng.uniform(0.9, 3.2)
    capacity = 1.3 * door                                     # rough number of people per second the gate passes
    kind = rng.choice(["calm", "slow_build_up", "surge", "gate_slows"], p=[.25, .3, .25, .2])
    base, start = rng.uniform(.3, .75) * capacity, rng.uniform(60, 130)
    if kind == "calm": plan = [(0, base), (start, base * rng.uniform(.6, 1.2))]
    elif kind == "slow_build_up":                             # the arrivals grow in small steps for 1 to 2 minutes
        top = rng.uniform(1.4, 2.6) * capacity
        plan = [(0, base)] + [(start + i * 12, base + (top - base) * (i + 1) / 8) for i in range(8)]
    elif kind == "surge": plan = [(0, base), (start, rng.uniform(1.6, 3) * capacity), (start + rng.uniform(40, 110), base)]
    else: plan = [(0, base * 1.2)]
    slow = (start, start + rng.uniform(50, 120), rng.uniform(.1, .4)) if kind == "gate_slows" else None
    return dict(kind=str(kind), length=length, width=width, door=door, door_at=rng.uniform(.25, .75) * width,
                plan=plan, slow=slow, sides=int(rng.integers(1, 4)), seconds=260)


def run(job):
    seed, out = job
    rng = np.random.default_rng(seed); s = scenario(rng); L, W, d, at = s["length"], s["width"], s["door"], s["door_at"]
    at = min(max(at, d / 2 + .3), W - d / 2 - .3); s["door_at"] = at
    room = Polygon([(0, 0), (L, 0), (L, W), (0, W)]); passage = Polygon([(L - .01, at - d / 2), (L + 3, at - d / 2), (L + 3, at + d / 2), (L - .01, at + d / 2)])
    sim = jps.Simulation(model=jps.CollisionFreeSpeedModel(), geometry=unary_union([room, passage]), dt=DT)
    gate = sim.add_exit_stage(Polygon([(L + 2, at - d / 2 + .02), (L + 2.95, at - d / 2 + .02), (L + 2.95, at + d / 2 - .02), (L + 2, at + d / 2 - .02)]))
    journey = sim.add_journey(jps.JourneyDescription([gate]))
    speeds, waiting, rows, slowed = {}, 0.0, [], False
    for i in range(int(s["seconds"] / DT)):
        t = i * DT
        rate = [r for a, r in s["plan"] if a <= t][-1]
        if i % 4 == 0:
            waiting = min(waiting + rng.poisson(rate * DT * 4), 30)
            for _ in range(int(waiting)):
                if sim.agent_count() >= MAX_PEOPLE: break
                side = rng.integers(s["sides"])
                p = [(rng.uniform(.3, 1.2), rng.uniform(.3, W - .3)), (rng.uniform(.5, L * .4), rng.uniform(.3, .9)), (rng.uniform(.5, L * .4), W - rng.uniform(.3, .9))][side]
                if len(list(sim.agents_in_range(p, .42))): continue
                v = float(np.clip(rng.normal(1.25, .2), .7, 1.8))
                k = sim.add_agent(jps.CollisionFreeSpeedModelAgentParameters(position=p, journey_id=journey, stage_id=gate, radius=.17, desired_speed=v, time_gap=float(rng.uniform(.5, 1.0))))
                speeds[k] = v; waiting -= 1
            if s["slow"]:                                      # people near the gate are held back for a while
                a, b, f = s["slow"]; on = a <= t < b
                if on or slowed:
                    for g in sim.agents(): g.model.desired_speed = speeds[g.id] * (f if on and g.position[0] > L - 2.5 else 1)
                slowed = on
        if i % SAVE_EVERY == 0: rows += [(i // SAVE_EVERY, g.id, *g.position) for g in sim.agents()]
        sim.iterate()
    a = np.array(rows, dtype=np.float32)
    np.savez_compressed(Path(out) / f"sim_{seed:04d}.npz", rows=a, info=json.dumps(s))
    return seed, s["kind"], len(speeds), int(np.bincount(a[:, 0].astype(int)).max())


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--runs", type=int, default=60); q.add_argument("--first", type=int, default=0)
    q.add_argument("--out", default="data/simulated"); q.add_argument("--workers", type=int, default=3); a = q.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True); t = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(run, [(k, a.out) for k in range(a.first, a.first + a.runs)]): print(*r, f"{time.time() - t:.0f}s", flush=True)
