"""Labels, windows and folds. All series here are SYNTHETIC unless a test says it reads the real label file."""
import re
from pathlib import Path

import numpy as np
import pytest

from m8_convlstm.data import WINDOW, window_targets
from m8_convlstm.labels import (DANGEROUS, IGNORE, SAFE, WARNING, behaviour_to_level, parse_label_file,
                                step_levels)
from m8_convlstm.splits import GROUPS, make_folds

SAMPLE = """%%%%behave label // behavior:
% 0:nothing
video01 = zeros(1,10);
video01(1,1:4)=5;
video01(1,5:7)= 3;   % comment
video01(1,8:end)= 1;
behavelabels{1} = video01;
video02 = zeros(1,6);
video02(1,1:end)=24;% video number
video02(1,1:end)=5;
video02(1,4:5)=0;
"""


def test_parse_follows_matlab_rules_overwrite_end_and_comments():
    labels = parse_label_file(SAMPLE)
    assert labels[1].tolist() == [5, 5, 5, 5, 3, 3, 3, 1, 1, 1]
    assert labels[2].tolist() == [5, 5, 5, 0, 0, 5]  # the 24 was overwritten by 5, then frames 4-5 set to 0


def test_range_outside_the_video_is_an_error():
    with pytest.raises(ValueError):
        parse_label_file("video01 = zeros(1,5);\nvideo01(1,3:9)=5;\n")


def test_behaviour_to_level_mapping():
    codes = np.array([5, 3, 4, 1, 2, 0])
    assert behaviour_to_level(codes).tolist() == [SAFE, WARNING, WARNING, DANGEROUS, DANGEROUS, IGNORE]


def test_panic_only_scheme_keeps_only_panic_as_dangerous_and_ignores_fights():
    codes = np.array([5, 3, 4, 1, 2, 0])
    assert behaviour_to_level(codes, "panic_only").tolist() == [SAFE, SAFE, SAFE, DANGEROUS, IGNORE, IGNORE]
    assert step_levels(np.array([5, 1, 2]), [0, 1, 2], "panic_only").tolist() == [SAFE, DANGEROUS, IGNORE]
    with pytest.raises(KeyError):
        behaviour_to_level(codes, "no_such_scheme")


def test_step_levels_uses_the_steps_source_frame_and_clips_at_the_end():
    behaviour = np.array([5, 5, 5, 3, 3, 1])           # label for frames 0..5
    assert step_levels(behaviour, [0, 3, 5, 7, 99]).tolist() == [SAFE, WARNING, DANGEROUS, DANGEROUS, DANGEROUS]


def test_window_targets_look_exactly_h_steps_ahead():
    y = np.arange(30) % 3                                  # a distinctive pattern, T = 30
    ends, targets = window_targets(y, window=8, horizons=(0, 5, 15))
    assert ends[0] == 7 and ends[-1] == 29 and len(ends) == 23
    for row, e in zip(targets, ends):
        assert row[0] == y[e]
        assert row[1] == (y[e + 5] if e + 5 < 30 else -1)
        assert row[2] == (y[e + 15] if e + 15 < 30 else -1)
    assert (targets[ends + 5 >= 30, 1] == -1).all() and (targets[ends + 15 >= 30, 2] == -1).all()


def test_future_target_never_uses_the_current_or_earlier_step():
    y = np.array([0] * 20 + [2] * 10)                      # onset of Dangerous at step 20
    ends, targets = window_targets(y, window=8, horizons=(0, 5))
    onset_window = np.where(ends == 15)[0][0]              # window ending 5 steps before the onset
    assert targets[onset_window, 0] == 0 and targets[onset_window, 1] == 2


def test_ignored_steps_stay_ignored_in_targets():
    y = np.array([0] * 10 + [-1] * 5 + [1] * 10)
    ends, targets = window_targets(y, window=4, horizons=(0,))
    assert (targets[(ends >= 10) & (ends < 15), 0] == -1).all()


def test_short_video_gives_no_windows():
    ends, targets = window_targets(np.zeros(WINDOW - 1, dtype=int))
    assert len(ends) == 0 and targets.shape[0] == 0


def test_folds_are_disjoint_cover_every_video_and_mix_the_kinds():
    folds = make_folds(5)
    everything = sorted(v for f in folds for v in f)
    assert everything == list(range(1, 32)) and len(set(everything)) == 31
    for fold in folds:
        assert any(v in GROUPS["panic"] for v in fold)      # every test fold contains panic videos
    assert max(len(f) for f in folds) - min(len(f) for f in folds) <= 1
    with pytest.raises(ValueError):
        make_folds(1)


REAL = Path(r"D:\ICBPS\data\med\raw\Motion Emotion Dataset(MED) annotation\dataset_frames_abnormal_labeling.m")


@pytest.mark.skipif(not REAL.is_file(), reason="MED label file not on this machine")
def test_real_label_file_has_31_videos_and_every_frame_labelled_in_range():
    labels = parse_label_file(REAL.read_text())
    assert sorted(labels) == list(range(1, 32))
    declared = sum(int(n) for n in re.findall(r"zeros\(1,\s*(\d+)\)", REAL.read_text()))  # lengths written in the file
    assert sum(len(v) for v in labels.values()) == declared
    assert set(np.unique(np.concatenate(list(labels.values())))) <= {0, 1, 2, 3, 4, 5}


def test_runs_from_flags_keep_only_long_runs():
    from m8_convlstm.external import runs_from_flags
    flags = [False] * 5 + [True] * 20 + [False] * 5 + [True] * 10 + [False] * 3 + [True] * 16
    assert runs_from_flags(flags, 15) == [(5, 24), (43, 58)]   # the 10-frame run is too short; the last ends the video


def test_overlay_detection_on_a_synthetic_video(tmp_path):
    """SYNTHETIC video: grey frames, with red text-like pixels in the top-left during frames 30-59."""
    import cv2
    from m8_convlstm.external import levels_from_runs, overlay_runs
    path = tmp_path / "s.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    for k in range(90):
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        if 30 <= k < 60:
            frame[10:30, 10:110] = (0, 0, 255)  # BGR red block
        writer.write(frame)
    writer.release()
    runs, n = overlay_runs(path)
    assert n == 90 and len(runs) == 1 and 28 <= runs[0][0] <= 32 and 57 <= runs[0][1] <= 61
    levels = levels_from_runs(runs, [0, 15, 30, 45, 60, 75])
    assert levels.tolist() == [0, 0, 2, 2, 0, 0] or levels.tolist() == [0, 0, 0, 2, 0, 0]  # codec may blur the first frames


def test_red_text_needs_enough_red_pixels():
    from m8_convlstm.external import is_red_text
    frame = np.full((240, 320, 3), 100, dtype=np.uint8)
    assert not is_red_text(frame)
    frame[5:8, 5:15] = (0, 0, 255)   # 30 red pixels
    assert is_red_text(frame)
    frame[5:8, 5:15] = (0, 0, 120)   # dark red is not "strong" red
    assert not is_red_text(frame)
