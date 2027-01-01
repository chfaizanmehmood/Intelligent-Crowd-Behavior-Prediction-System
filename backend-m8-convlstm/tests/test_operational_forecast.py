"""Synthetic maps and weights test the inference contract, not crowd accuracy."""
import numpy as np
import pytest
import torch

from m8_convlstm import operational_forecast as op


class Probe:
    name, memory = "synthetic", 16

    def predict(self, x):
        self.last = x.copy()
        return np.zeros((1, 3, 7, 7, 14)), np.zeros((1, 7, 14))


def test_causal_resampling_keeps_people_and_converts_motion():
    net = Probe()
    stream = op.Stream(net)
    x = np.zeros((3, 18, 32), np.float32)
    x[1:] = .02
    rows = []
    for i in range(1, 86):
        x[0, 2, 4] = i
        row = stream.push(i / 10, x)
        if row:
            rows.append(row)
    assert [r["timeS"] for r in rows] == [8., 8.5]
    assert net.last.shape == (1, 16, 3, 9, 16)
    assert np.allclose(net.last[0, :, 0].sum((1, 2)), np.arange(10, 86, 5))
    assert np.allclose(net.last[0, :, 1:], .04)
    assert rows[0]["peaks"] == []


def test_no_forecast_across_gap_or_backwards_time():
    stream = op.Stream(Probe())
    step = np.zeros((3, 18, 32))
    for t in range(1, 40):
        assert stream.push(t / 5, step) is None
    assert stream.push(10., step) is None
    assert stream.push(10.5, step) is None
    with pytest.raises(ValueError):
        stream.push(10.5, step)
    with pytest.raises(ValueError):
        stream.push(11., step[:, :5])
    with pytest.raises(ValueError):
        stream.push(11., step + np.nan)


def test_peak_excludes_sparse_areas_and_preserves_horizons():
    scores = np.zeros((3, 7, 7, 14))
    counts = np.zeros((7, 14))
    scores[:, 0, 3, 1] = 1
    scores[:, 0, 5, 10] = [.21, .44, .39]
    counts[5, 10] = 5
    result = op.peaks(scores, counts)
    assert len(result) == 4
    assert result[0] == [{"score": s, "x": 10, "y": 5} for s in [.21, .44, .39]]


def test_loaded_forecast_needs_baseline_and_network(tmp_path):
    model = op.make_net(2, 7)
    with torch.no_grad():
        model.out[-1].bias.fill_(.75)
    bundle = dict(version=1, labels=list(op.ALL), horizons=list(op.HORIZONS), memory=16, hidden=2,
                  state=model.state_dict(), name="test", baseline=dict(mean=torch.zeros(12),
                  std=torch.ones(12), weight=torch.zeros(21, 12), bias=torch.full((21,), .25)))
    path = tmp_path / "synthetic.pt"
    torch.save(bundle, path)
    net = op.load_forecast(path)
    x = np.zeros((1, 16, 3, 9, 16))
    scores, counts = net.predict(x)
    assert scores.shape == (1, 3, 7, 7, 14)
    assert np.allclose(scores, 1 / (1 + np.exp(-1)))
    assert not counts.any()
    with pytest.raises(ValueError):
        net.predict(x[:, 1:])
    with pytest.raises(ValueError):
        op.Predictor({**bundle, "horizons": [10, 5, 3]})


@pytest.mark.parametrize("maximum,preview,shown", [(2.99,False,False),(3,True,True),(4.23,True,True),(5,False,True)])
def test_coverage_fallback(maximum, preview, shown):
    class Crowd(Probe):
        def predict(self, x):
            scores, counts = super().predict(x)
            counts[0, 1, 2] = maximum
            scores[0, :, :, 1, 2] = .42
            return scores, counts
    stream = op.Stream(Crowd())
    for i in range(1, 17):
        row = stream.push(i / 2, np.zeros((3, 18, 32)))
    assert row["provisional"] == preview and bool(row["peaks"]) == shown
    if shown:
        assert row["peaks"][0][2]["score"] == .42

def test_optional_current_readout_preserves_future_channels():
    class WithCurrent(Probe):
        current = torch.nn.Linear(21, 4)
        def predict(self, x):
            return np.full((1, 3, 7, 7, 14), .2, np.float32), np.full((1, 7, 14), 6, np.float32)

    stream = op.Stream(WithCurrent())
    step = np.zeros((3, 18, 32), dtype=np.float32)
    row = None
    for i in range(1, 17):
        row = stream.push(i / 2, step)
    assert stream.describe()["horizonsS"] == [3, 5, 10, 0]
    assert row["peaks"][0][0]["score"] == .2
    assert len(row["peaks"][0]) == 4
