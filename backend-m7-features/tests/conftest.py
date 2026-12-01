"""SYNTHETIC M4, M5 and M6 results. Every number here is made up so the answer is known.

Each density map is filled with its own frame_index, and each flow step with its LATER frame's
index / 1000 (x) and minus that (y). So any mix-up in alignment is visible in the values.
"""
from dataclasses import asdict

import numpy as np
import pytest

from m4_density.shared_config import AnalysisConfig
from m5_flow.services.analysis import density_fingerprint
from m6_abnormal.services.analysis import INDICATORS

REGIONS = [f"r{r}c{c}" for r in range(3) for c in range(3)]


def make_inputs(n_frames=12, video_id="a" * 32):
    config = asdict(AnalysisConfig())
    index = [i * 5 for i in range(n_frames)]
    times = [round(i * 0.2, 4) for i in range(n_frames)]
    size = {"width": 640, "height": 360}

    density_maps = np.stack([np.full((18, 32), value, dtype=np.float32) for value in index])
    density = {
        "video_id": video_id, "created_at": "synthetic-m4", "config": config,
        "input": {"sampling": {"effective_fps": 5.0}, "frame_size": size},
        "frames": [{
            "frame_index": fi, "timestamp_s": t, "map_index": i, "person_count": 10 + i,
            "count_change": None if i == 0 else 1, "count_smoothed": 10.0 + i,
            "centre_of_mass": {"x_norm": 0.25, "y_norm": 0.75},
            "regions": [{"region_id": r, "count": i, "count_change": None if i == 0 else 1}
                        for r in REGIONS],
        } for i, (fi, t) in enumerate(zip(index, times))],
    }
    flow_maps = np.zeros((n_frames - 1, 2, 18, 32), dtype=np.float32)
    for j in range(n_frames - 1):
        flow_maps[j, 0] = index[j + 1] / 1000
        flow_maps[j, 1] = -index[j + 1] / 1000
    flow = {
        "video_id": video_id, "created_at": "synthetic-m5", "config": dict(config),
        "input": {"frame_size": dict(size),
                  "density_fingerprint": density_fingerprint(density, density_maps)},
        "summary": {"effective_fps": 5.0},
        "flow_maps": {"channels": ["dx_norm_step", "dy_norm_step"]},
        "regions": [{"region_id": r} for r in REGIONS],
        "frame_index_list": index[1:],
        "frames": [{
            "frame_index": index[j + 1], "previous_frame_index": index[j], "flow_index": j,
            "timestamp_s": times[j + 1],
            "crowd_only": {"cells": 4, "speed_norm_step": 0.01 * (j + 1), "speed_std_norm_step": 0.001,
                           "direction_coherence": 0.5, "still_fraction": 0.25,
                           "speed_change_norm_step": None if j == 0 else 0.01},
            "regions": [{"opposing_score": 0.3} for _ in REGIONS],
        } for j in range(n_frames - 1)],
    }
    behaviour = {
        "video_id": video_id,
        "input": {"effective_fps": 5.0, "flow_created_at": "synthetic-m5",
                  "density_fingerprint": flow["input"]["density_fingerprint"]},
        "frames": [{"frame_index": index[j + 1], "timestamp_s": times[j + 1],
                    **{f"{n}_score": 0.2 for n in INDICATORS},
                    **{f"{n}_active": 0 for n in INDICATORS},
                    **{f"{n}_evaluable": 1 for n in INDICATORS}} for j in range(n_frames - 1)],
    }
    return {"density": density, "density_maps": density_maps, "flow": flow,
            "flow_maps": flow_maps, "behaviour": behaviour}


@pytest.fixture
def inputs():
    return make_inputs()
