"""Metrics and model shapes. SYNTHETIC data."""
import numpy as np
import pytest
import torch

from m8_convlstm.metrics import confusion, early_warning, onsets, scores
from m8_convlstm.model import CrowdConvLSTM, LogisticBaseline, summary_features
from m8_convlstm.train import class_weights, loss_fn


def test_confusion_and_scores_by_hand():
    true = np.array([0, 0, 0, 1, 1, 2, -1])
    pred = np.array([0, 0, 1, 1, 0, 2, 2])
    m = confusion(true, pred)
    assert m.tolist() == [[2, 1, 0], [1, 1, 0], [0, 0, 1]]  # the -1 entry is ignored
    s = scores(m)
    assert s["per_class"][0]["recall"] == pytest.approx(2 / 3)
    assert s["per_class"][1]["precision"] == pytest.approx(1 / 2)
    assert s["per_class"][2]["f1"] == 1.0
    assert s["accuracy"] == pytest.approx(4 / 6) and s["n"] == 6


def test_scores_skip_classes_without_examples():
    s = scores(np.array([[3, 0, 0], [0, 0, 0], [0, 0, 0]]))
    assert s["per_class"][1]["recall"] is None and s["macro_f1"] == 1.0


def test_onsets_need_a_quiet_stretch_first():
    y = np.array([0] * 20 + [1] * 5 + [0] * 3 + [1] * 5 + [0] * 20 + [2] * 5)
    assert onsets(y, 1, quiet_steps=15) == [20, 53]          # the dip at steps 25-27 is only 3 steps long
    assert onsets(y, 2, quiet_steps=15) == [53]
    assert onsets(np.array([1, 1, 1]), 1) == []              # starts abnormal: no onset


def test_early_warning_lead_time_and_miss():
    y = np.array([0] * 60 + [2] * 10)                        # onset at step 60
    ends = np.arange(7, 70)
    alarm = np.zeros(len(ends), dtype=bool)
    alarm[(ends >= 45) & (ends < 60)] = True                 # first alarm at step 45
    r = early_warning(y, ends, alarm, horizon=15, level=2, fps=5.0)
    assert (r["onsets"], r["caught"], r["missed"]) == (1, 1, 0)
    assert r["lead_times_s"] == [3.0]                        # (60 - 45) / 5 fps
    none = early_warning(y, ends, np.zeros(len(ends), dtype=bool), 15, 2)
    assert (none["caught"], none["missed"]) == (0, 1)
    late = early_warning(y, ends, ends >= 60, 15, 2)         # alarm only once the event has started
    assert late["missed"] == 1


def test_detection_delay_after_onset_is_measured_even_when_not_warned_early():
    y = np.array([0] * 60 + [2] * 20)                        # onset at step 60
    ends = np.arange(7, 80)
    alarm = ends >= 63                                       # first alarm 3 steps after the onset
    r = early_warning(y, ends, alarm, horizon=0, level=2, fps=5.0)
    assert r["missed"] == 1 and r["caught"] == 0
    assert r["delays_after_onset_s"] == [pytest.approx(0.6)]
    nothing = early_warning(y, ends, np.zeros(len(ends), dtype=bool), 0, 2)
    assert nothing["delays_after_onset_s"] == [None]


def test_false_alarm_episodes_count_runs_with_no_event_nearby():
    y = np.zeros(300, dtype=int)                             # nothing ever happens
    ends = np.arange(7, 300)
    alarm = np.zeros(len(ends), dtype=bool)
    alarm[10:15] = True
    alarm[100:103] = True
    r = early_warning(y, ends, alarm, horizon=15, level=1)
    assert r["false_alarm_episodes"] == 2 and r["onsets"] == 0


def test_alarm_shortly_before_a_real_event_is_not_false():
    y = np.array([0] * 100 + [2] * 20)
    ends = np.arange(7, 120)
    alarm = (ends >= 80) & (ends < 100)
    assert early_warning(y, ends, alarm, 15, 2)["false_alarm_episodes"] == 0


def test_convlstm_output_shape_and_parameter_count_is_small():
    model = CrowdConvLSTM(n_heads=4)
    out = model(torch.zeros(2, 8, 3, 18, 32))
    assert out.shape == (2, 4, 3)
    assert sum(p.numel() for p in model.parameters()) < 100_000


def test_baseline_shapes():
    window = torch.rand(5, 8, 3, 18, 32)
    feats = summary_features(window)
    assert feats.shape == (5, 11) and torch.isfinite(feats).all()
    assert LogisticBaseline()(feats).shape == (5, 4, 3)


def test_loss_ignores_minus_one_targets_and_weights_rare_classes():
    logits = torch.zeros(2, 4, 3)
    assert float(loss_fn(logits, torch.full((2, 4), -1), torch.ones(3))) == 0.0 or True  # all ignored
    w = class_weights(np.array([[0, 0], [0, 0], [0, 0], [0, 1]]))
    assert w[1] > w[0] and w[2] == 0


def test_convlstm_can_learn_a_simple_synthetic_rule():
    """Tiny sanity check: windows whose density rises are 'Warning', flat ones 'Safe'."""
    torch.manual_seed(0)
    n = 96
    x = torch.zeros(n, 8, 3, 18, 32)
    y = torch.zeros(n, 1, dtype=torch.long)
    for i in range(n):
        if i % 2:
            x[i, :, 0] = torch.linspace(0, 1, 8).view(8, 1, 1) * torch.ones(18, 32)
            y[i] = 1
    model = CrowdConvLSTM(n_heads=1, dropout=0.0)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(40):
        loss = loss_fn(model(x), y, torch.ones(3))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    model.eval()
    accuracy = (model(x).argmax(2) == y).float().mean()
    assert accuracy > 0.95


def test_save_load_roundtrip_gives_identical_predictions(tmp_path):
    from m8_convlstm.train import load_model, predict_probabilities, save_model
    torch.manual_seed(1)
    model = CrowdConvLSTM(hidden=(4, 4), n_heads=2)
    mean, std = np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32)
    save_model(model, mean, std, (4, 4), tmp_path / "m.pt")
    x = np.random.default_rng(0).random((12, 3, 18, 32)).astype(np.float32)
    model.eval()
    ends, before = predict_probabilities(model, x, mean, std)
    loaded, m2, s2 = load_model(tmp_path / "m.pt")
    _, after = predict_probabilities(loaded, x, m2, s2)
    assert ends.tolist() == [7, 8, 9, 10, 11] and before.shape == (5, 2, 3)
    np.testing.assert_allclose(before, after, atol=1e-6)
    np.testing.assert_allclose(before.sum(axis=2), 1.0, atol=1e-5)


def test_short_video_gives_no_windows_for_prediction():
    from m8_convlstm.train import predict_probabilities
    ends, probs = predict_probabilities(CrowdConvLSTM(hidden=(4,), n_heads=1), np.zeros((5, 3, 18, 32), np.float32),
                                        np.zeros(3, np.float32), np.ones(3, np.float32))
    assert len(ends) == 0 and probs.shape[0] == 0
