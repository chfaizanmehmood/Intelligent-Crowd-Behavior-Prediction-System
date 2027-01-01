"""Small deterministic tests for threshold selection and smoothing."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from phase2_calibrate import operating_point
from phase2_panel import gate
from phase2_strict import strict


def test_calibration_rejects_rare_runs():
    y=np.array([True,False]*3)
    for ids in (np.array([0,1,0,2,0,3]),np.array([0,1,2,1,3,1])):
        assert operating_point(y.astype(float),y,ids,False)['cutoff'] is None
        assert strict(y.astype(float),y,ids) is None


def test_equal_scores_cannot_be_separated():
    y=np.array([True,False]*3)
    ids=np.repeat(np.arange(3),2)
    assert operating_point(np.ones(6),y,ids,True)['cutoff'] is None
    assert strict(np.ones(6),y,ids) is None


def test_horizon_specific_cutoff():
    y=np.array([True,False]*3)
    ids=np.repeat(np.arange(3),2)
    for level in (.01,.5,.9):
        scores=np.where(y,level,level/2)
        for scene in (True,False):
            assert operating_point(scores,y,ids,scene)['cutoff']==level
        assert strict(scores,y,ids)==level


def test_state_resets_across_clip_and_missing():
    x=np.array([2,2,2,2,2,2,2,2,0,0,0])[:,None]
    reset=np.zeros(len(x),bool)
    reset[[0,3]]=True
    valid=np.ones(len(x),bool)
    valid[5]=False
    out=gate(x,valid,reset,[(.5,1,.8)])
    assert out[:,0].tolist()==[False,True,True,False,True,False,False,True,True,True,False]

