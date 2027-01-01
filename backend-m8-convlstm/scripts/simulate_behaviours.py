"""SIMULATED crowds for every behaviour: nobody here is real. Uses JuPedSim (free pedestrian simulator), same as simulate_crowds.py.

  D:\\ICBPS\\tmp\\posterenv\\Scripts\\python.exe backend-m8-convlstm\\scripts\\simulate_behaviours.py --runs 480

Each run is one 100 s scene seen from straight above (16 x 9 m, like the Juelich recordings). Saved 5 times per second: person, step, x, y.
The scene only makes a behaviour LIKELY. Whether it really happened is measured afterwards from the positions (m8_convlstm/behaviour.py),
in exactly the same way as for real recordings. So the label is never just the name of the scene.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jupedsim as jps
import numpy as np
from shapely import Polygon
from shapely.ops import unary_union

SCENES = ("calm", "two_way", "narrow_exit", "stop_and_go", "crossing", "hurry", "gathering", "panic")
OPEN = ("open_calm", "open_meet", "open_hurry", "open_panic", "jam_outside", "open_waves")      # no gate or wall in the picture
FIRST_OPEN = 960                                      # run numbers from here on are open places, below it the first 8 scenes
DT, STEP, SECONDS, MAX_PEOPLE = 0.05, 4, 100, 170     # simulated seconds per calculation; every 4th is saved (0.2 s)
L0, L1 = -7.0, 23.0                                   # the world is longer than the picture (0 to 16 m), so people walk in and out


def box(x0, y0, x1, y1): return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def plan(rng, scene):
    """Every size, number and moment is drawn at random, so no two runs are alike."""
    w = rng.uniform(3, 8.6) if scene != "panic" and scene != "gathering" else rng.uniform(6, 8.8)
    p = dict(scene=scene, width=w, y0=4.5 - w / 2, speed=rng.uniform(1.1, 1.45), spread=rng.uniform(.12, .28), rate=rng.uniform(.25, 1.0) * w,
             share=rng.uniform(.25, .75) if scene == "two_way" else rng.choice([0, 1, .15]), start=rng.uniform(25, 65), long=rng.uniform(5, 20), gap=rng.uniform(.5, 1.1))
    if scene == "calm": p["rate"] *= .35
    if scene == "narrow_exit": p |= dict(door=rng.uniform(.8, 2.4), door_x=rng.uniform(9, 14), share=0., rate=rng.uniform(.5, 1.3) * w)
    if scene == "stop_and_go": p |= dict(stop=rng.uniform(1.5, 6), go=rng.uniform(2, 6), line=rng.uniform(8, 16), share=0., rate=rng.uniform(.5, 1.1) * w)
    if scene == "hurry": p |= dict(factor=rng.uniform(1.5, 2.4), react=rng.uniform(.1, 1.5))
    if scene == "gathering": p |= dict(at=[rng.uniform(4, 12), 4.5 + rng.uniform(-.2, .2) * w], leave=rng.uniform(.5, 1), size=rng.uniform(.8, 2.5))
    if scene == "panic": p |= dict(source=[rng.uniform(1, 15), rng.uniform(1.5, 7.5)], run=rng.uniform(2.2, 3.6), react=rng.uniform(.1, .8), wave=rng.uniform(4, 15),
                                   crowd=int(rng.integers(15, 90)), stand=rng.uniform(0, .9))
    return p


def plan_open(rng, scene):
    """An open square or street: people come from everywhere and go anywhere. What causes the trouble can lie outside the picture."""
    p = dict(scene=scene, width=15., y0=-3., speed=rng.uniform(1.0, 1.45), spread=rng.uniform(.12, .3), rate=rng.uniform(1, 7), share=rng.uniform(0, .5), start=rng.uniform(25, 65), long=rng.uniform(5, 25),
             gap=rng.uniform(.5, 1.1), main=rng.uniform(0, 1), stay=rng.uniform(0, .3))       # main: share with one common direction; stay: share who stop and stand
    if scene == "open_calm": p["rate"] *= .5
    if scene == "open_meet": p |= dict(at=[rng.uniform(-1, 17), rng.uniform(-1, 10)], size=rng.uniform(1, 3.5), rate=rng.uniform(2, 7), leave=rng.uniform(.5, 1))
    if scene == "open_hurry": p |= dict(factor=rng.uniform(1.5, 2.6), react=rng.uniform(.1, 2))
    if scene == "open_panic": p |= dict(source=[rng.uniform(-5, 21), rng.uniform(-3, 12)], run=rng.uniform(2.2, 3.8), react=rng.uniform(.1, 1), wave=rng.uniform(4, 15), crowd=int(rng.integers(15, 110)), stand=rng.uniform(0, .9))
    if scene == "jam_outside": w = rng.uniform(5, 10); p |= dict(width=w, y0=rng.uniform(-1, 10 - w), door=rng.uniform(.8, 2.2), door_x=rng.uniform(16.3, 19), share=0., rate=rng.uniform(.5, 1.3) * w)
    if scene == "open_waves": w = rng.uniform(4, 10); p |= dict(width=w, y0=rng.uniform(-1, 10 - w), stop=rng.uniform(1.5, 6), go=rng.uniform(2, 6), line=rng.uniform(15, 19), share=0., rate=rng.uniform(.5, 1.1) * w)
    return p


def edge_point(rng, side):
    """A point just outside the picture. side: 0 left, 1 right, 2 top, 3 bottom"""
    return [(rng.uniform(-3.2, -2), rng.uniform(-2, 11)), (rng.uniform(18, 19.2), rng.uniform(-2, 11)), (rng.uniform(-2, 18), rng.uniform(-2.5, -1.5)), (rng.uniform(-2, 18), rng.uniform(10.5, 11.5))][side]


def run(job):
    seed, out = job; rng = np.random.default_rng(seed); wide = seed >= FIRST_OPEN; scene = OPEN[seed % len(OPEN)] if wide else SCENES[seed % len(SCENES)]; p = (plan_open if wide else plan)(rng, scene)
    square = wide and scene not in ("jam_outside", "open_waves"); w, y0, y1 = p["width"], p["y0"], p["y0"] + p["width"]; ways = (int(rng.integers(4)), int(rng.integers(4)))
    ground = box(L0, y0, L1, y1) if not square else box(L0, -7, L1, 16)
    if scene in ("narrow_exit", "jam_outside"):
        a = rng.uniform(y0 + .1, y1 - p["door"] - .1); b = a + p["door"]; p["door_y"] = (a + b) / 2; ground = unary_union([box(L0, y0, p["door_x"], y1), box(p["door_x"] - .01, a, L1, b)])
    if scene == "crossing": c, half = rng.uniform(5, 11), rng.uniform(1.5, 3.5); p["cross"] = [c - half, c + half]; ground = unary_union([ground, box(c - half, -6, c + half, 15)])
    sim = jps.Simulation(model=jps.AnticipationVelocityModel(rng_seed=seed), geometry=ground, dt=DT); stage = sim.add_direct_steering_stage(); journey = sim.add_journey(jps.JourneyDescription([stage]))
    who, rows, waiting = {}, [], 0.0                   # who: id -> [own speed, kind, target, reaction time]
    inside = lambda v, lo, hi: float(np.clip(v, lo + .35, hi - .35))

    def add(pos, kind, target):
        if sim.agent_count() >= MAX_PEOPLE or len(list(sim.agents_in_range(pos, .45))): return False
        v = float(np.clip(rng.normal(p["speed"], p["spread"]), .6, 2)); k = sim.add_agent(jps.AnticipationVelocityModelAgentParameters(position=pos, journey_id=journey, stage_id=stage, radius=.17, desired_speed=v, time_gap=float(np.clip(rng.normal(p["gap"], .15), .3, 1.4))))
        who[k] = [v, kind, target, rng.exponential(1.)]; return True

    if scene == "open_panic":
        for _ in range(p["crowd"]): q = (rng.uniform(-3, 19), rng.uniform(-3, 12)); add(q, "stand" if rng.random() < p["stand"] else "stroll", q)
    if scene == "panic":                               # people stand or stroll about in an open place before it starts
        for _ in range(p["crowd"]):
            q = (rng.uniform(.5, 15.5), rng.uniform(y0 + .4, y1 - .4)); add(q, "stand" if rng.random() < p["stand"] else "stroll", q)
    for i in range(int(SECONDS / DT)):
        t = i * DT; event = p["start"] <= t < p["start"] + p["long"]
        if i % STEP == 0:
            rate = p["rate"] * (.3 if scene in ("panic", "gathering", "open_panic") else 1) * (1.8 if scene in ("gathering", "open_meet") and t > p["start"] else 1)
            waiting = min(waiting + rng.poisson(rate * DT * STEP), 12)
            if scene in ("panic", "open_panic") and t > p["start"]: waiting = 0
            for _ in range(int(waiting) if square else 0):
                a, b = ways if rng.random() < p["main"] else (int(rng.integers(4)), int(rng.integers(4))); q, goal, kind = edge_point(rng, a), edge_point(rng, b), "walk"
                if scene == "open_meet" and rng.random() < .8: kind = "gather"; r, z = p["size"] * np.sqrt(rng.random()), rng.uniform(0, 6.28); goal = (p["at"][0] + 1.3 * r * np.cos(z), p["at"][1] + r * np.sin(z))
                elif rng.random() < p["stay"]: kind = "stand"; goal = (rng.uniform(0, 16), rng.uniform(0, 9))
                waiting -= add(q, kind, goal)
            for _ in range(0 if square else int(waiting)):
                y = rng.uniform(y0 + .35, y1 - .35); back = rng.random() < p["share"]; kind = "left" if back else "right"; q = (rng.uniform(18.5, 19.6) if back else rng.uniform(-3.6, -2.5), y)
                if scene == "crossing" and rng.random() < .5: q = (rng.uniform(p["cross"][0] + .35, p["cross"][1] - .35), rng.uniform(-3.6, -2.5)); kind = "down"
                if scene == "gathering" and rng.random() < .8: kind = "gather"; a = rng.uniform(0, 6.28); r = p["size"] * np.sqrt(rng.random()); spot = (p["at"][0] + 1.5 * r * np.cos(a), inside(p["at"][1] + r * np.sin(a), y0, y1))
                waiting -= add(q, kind, spot if kind == "gather" else q)
            gone = []
            for g in sim.agents():
                v, kind, goal, slow = who[g.id]; x, y = g.position; speed = v
                if kind == "right": goal = (19.9, inside(y, y0, y1)) if scene not in ("narrow_exit", "jam_outside") else ((22.5, p["door_y"]) if x > p["door_x"] - .15 else (p["door_x"] + .5, p["door_y"]))
                elif kind == "left": goal = (-3.9, inside(y, y0, y1))
                elif kind == "down": goal = (inside(x, *p["cross"]), 12.9)
                elif kind == "stroll" and np.hypot(x - goal[0], y - goal[1]) < .6: goal = (rng.uniform(.5, 15.5), rng.uniform(y0 + .4, y1 - .4))
                elif kind == "walk" and np.hypot(x - goal[0], y - goal[1]) < .7: gone.append(g.id); continue
                elif kind in ("stand", "gather") and np.hypot(x - goal[0], y - goal[1]) < .4: speed = 0.
                if kind == "stroll": speed = v * .6
                if kind == "gather" and t > p["start"] + 25 + 10 * slow and p["leave"] > .6: who[g.id][1] = "right" if not square else "walk"; goal = goal if not square else edge_point(rng, int(rng.integers(4)))
                if scene in ("stop_and_go", "open_waves") and (t % (p["stop"] + p["go"])) < p["stop"] and p["line"] - 1.2 < x < p["line"]: speed = 0.
                if scene in ("hurry", "open_hurry") and event and t > p["start"] + slow * p["react"]: speed = v * p["factor"]
                if scene == "panic" and t > p["start"]:                       # the fright spreads from one point; everybody runs away from it
                    far = np.hypot(x - p["source"][0], y - p["source"][1])
                    if t > p["start"] + far / p["wave"] + slow * p["react"]: goal = (19.9 if x >= p["source"][0] else -3.9, inside(y, y0, y1)); speed = min(p["run"] * v / p["speed"], 4.5)
                if scene == "open_panic" and t > p["start"]:                  # no gate: everybody runs straight away from the fright
                    dx, dy = x - p["source"][0], y - p["source"][1]; far = np.hypot(dx, dy) + 1e-3
                    if t > p["start"] + far / p["wave"] + slow * p["react"]: goal = (float(np.clip(x + 8 * dx / far, -6.5, 22.5)), float(np.clip(y + 8 * dy / far, -6.5, 15.5))); speed = min(p["run"] * v / p["speed"], 4.5)
                    if x < -3.3 or x > 19.3 or y < -3.3 or y > 12.3: gone.append(g.id); continue
                who[g.id][2] = goal; g.target = goal; g.model.desired_speed = speed
                if x > (21 if scene == "jam_outside" else 19.3) or (x < -3.3 and (kind in ("left", "stroll", "stand") or (scene == "panic" and t > p["start"]))) or y > 12.3: gone.append(g.id)
                if (0 <= x <= 16 and 0 <= y <= 9) or wide: rows.append((g.id, i // STEP, x, y))
            for k in gone: sim.mark_agent_for_removal(k)
        try: sim.iterate()
        except RuntimeError as problem:                # now and then somebody is squeezed through a wall: the scene is thrown away, never repaired
            return seed, scene, "THROWN AWAY", str(problem)[:60]
    a = np.array(rows, dtype=np.float32).reshape(-1, 4)
    np.savez_compressed(Path(out) / f"{scene}_{seed:04d}.npz", rows=a, info=json.dumps(p))
    return seed, scene, len(who), int(np.bincount(a[:, 1].astype(int)).max()) if len(a) else 0


if __name__ == "__main__":
    q = argparse.ArgumentParser(); q.add_argument("--runs", type=int, default=480); q.add_argument("--first", type=int, default=0)
    q.add_argument("--out", default="data/simulated_behaviours/runs"); q.add_argument("--workers", type=int, default=6); a = q.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True); t = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        for r in pool.map(run, [(k, a.out) for k in range(a.first, a.first + a.runs)]): print(*r, f"{time.time() - t:.0f}s", flush=True)
