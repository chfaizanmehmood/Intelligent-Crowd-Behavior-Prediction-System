"""Synthetic unit tests only. No training material or model outputs are needed."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import phase1_score as p


def test_horizon_does_not_read_past_or_wrong_future():
    y = np.arange(64)
    assert [p.future(y, 15, h) for h in (3, 5, 10)] == [21, 25, 35]


def test_gate_matches_dashboard_including_gaps():
    score = np.array([.5, .6, .3, .25, .26, .23] + [.1]*10 + [.7]*7)
    allow = np.ones(len(score), bool)
    allow[-4] = False
    # A single block, congestion only. The actual dashboard smooths peak risk.
    counts = np.where(allow, 6, 0)[:,None,None]
    scores = np.zeros((len(score),3,7,1,1))
    scores[:,0,0,0,0] = score
    clip, _ = p.rows_for_run(scores,counts)
    levels = p.panel([clip])[0][:,0,2]
    np.testing.assert_array_equal(p.smooth_blocks(score[:,None],allow[:,None])[:,0],levels>0)
    assert levels[1] == -1 and levels[2] == 1 and levels[14] == 1 and levels[15] == 0
    assert levels[-4] == -2 and levels[-3] == -1 and levels[-1] == 2


def test_eligibility_and_standstill():
    s = np.zeros((3,3,7,1,2))
    s[:,:,2] = .97
    s[:,:,:,0,1] = .99
    clip, allowed = p.rows_for_run(s,np.array([[[5.,4.]],[[3.,2.]],[[2.,2.]]]))
    assert allowed.tolist() == [[[True,False]], [[True,False]], [[False,False]]]
    assert p.panel([clip])[0][:,0].tolist() == [[2,0,0],[2,0,0],[-2,-2,-2]]


def test_missing_class_not_perfect_recall():
    result = p.metrics(np.zeros(8,bool),np.zeros(8,bool))
    assert result['accuracy']==1 and result['recall'] is None and result['precision'] is None
    y=np.array([True,False,True,False])
    assert p.metrics(y,np.ones(4,bool))['precision']==.5



def test_exact_start_excludes_active_and_repeated_events():
    y = np.zeros((40,3),bool)
    y[21] = True
    y[15,1] = True
    y[19,2] = True
    assert p.exact_start(y,np.array([15]),3).tolist() == [[True,False,False]]
