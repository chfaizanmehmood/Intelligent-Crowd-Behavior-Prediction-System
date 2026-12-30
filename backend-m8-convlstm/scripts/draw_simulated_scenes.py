"""Draw one SYNTHETIC scene of each type as moving dots, seen from above, 5 times faster than real time.

  python backend-m8-convlstm\\scripts\\draw_simulated_scenes.py      -> data\\simulated_videos\\four_scenes.mp4
Dot colour = people per m2 around that person: green below 2, orange 2 to 4, red 4 or more.
"""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/simulated_videos"
W, H, FONT = 640, 400, cv2.FONT_HERSHEY_SIMPLEX
NAMES = {"calm": "Calm", "slow_build_up": "Slow build-up", "surge": "Surge", "gate_slows": "Gate slows"}


def around(p):
    """People per m2 within 1 m of each person."""
    return (((p[:, None] - p[None]) ** 2).sum(-1) < 1).sum(1) / np.pi


def panel(rows, info, second, frame):
    img = np.full((H, W, 3), 255, np.uint8); L, B = info["length"], info["width"]; s = min((W - 40) / (L + 3), (H - 90) / B); x0, y0 = 20, 65
    at = lambda x, y: (int(x0 + x * s), int(y0 + y * s)); a, b = info["door_at"] - info["door"] / 2, info["door_at"] + info["door"] / 2
    for p, q in (((0, 0), (L, 0)), ((0, B), (L, B)), ((0, 0), (0, B)), ((L, 0), (L, a)), ((L, b), (L, B)), ((L, a), (L + 3, a)), ((L, b), (L + 3, b))): cv2.line(img, at(*p), at(*q), (90, 70, 40), 2)
    p = rows[rows[:, 0] == frame][:, 2:]; d = around(p) if len(p) else []
    for (x, y), v in zip(p, d): cv2.circle(img, at(x, y), max(3, int(.2 * s)), (60, 160, 60) if v < 2 else (0, 150, 255) if v < 4 else (40, 40, 220), -1, cv2.LINE_AA)
    cv2.putText(img, NAMES[info["kind"]], (20, 28), FONT, .75, (60, 40, 20), 2, cv2.LINE_AA)
    cv2.putText(img, f"second {second}   people {len(p)}", (20, 52), FONT, .5, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (210, 210, 210), 1); return img


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); chosen = {}
    for f in sorted((ROOT / "data/simulated_test").glob("sim_*.npz")):
        with np.load(f) as z: info = json.loads(str(z["info"])); rows = z["rows"] if info["kind"] not in chosen else None
        if rows is None: continue
        if info["kind"] != "calm" and np.bincount(rows[:, 0].astype(int)).max() < 120: continue     # show one where a crowd forms
        chosen[info["kind"]] = (rows, info); print(info["kind"], f.stem)
        if len(chosen) == 4: break
    raw = OUT / "raw.mp4"; video = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, (2 * W, 2 * H + 40))
    for frame in range(0, 260 * 5):                                                                # 5 saved positions per second, shown at 25
        q = [panel(*chosen[k], frame // 5, frame) for k in NAMES]
        top = np.full((40, 2 * W, 3), (70, 40, 20), np.uint8)
        cv2.putText(top, "SIMULATED people, not real video. 5x speed. Green: below 2 per m2, orange: 2 to 4, red: 4 or more", (15, 26), FONT, .6, (255, 255, 255), 1, cv2.LINE_AA)
        full = np.vstack([top, np.hstack(q[:2]), np.hstack(q[2:])]); video.write(full)
        if frame == 1000: cv2.imwrite(str(OUT / "four_scenes_second_200.png"), full)
    video.release(); ff = next(iter(ROOT.parent.glob("ffmpeg*/**/ffmpeg.exe")), None) if ROOT.parent.exists() else None; final = OUT / "four_scenes.mp4"
    if ff and subprocess.run([str(ff), "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", str(final)]).returncode == 0: raw.unlink()
    else: raw.replace(final)
    print(final, round(final.stat().st_size / 1e6, 1), "MB")
