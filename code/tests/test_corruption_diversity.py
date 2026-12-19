import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from experiments.geometry import cosine, paired_auc


def test_cosine_distinguishes_alignment_and_undefined_zero_shift():
    a=np.array([[1.,0.],[1.,0.],[1.,0.],[0.,0.]])
    b=np.array([[1.,0.],[0.,1.],[-1.,0.],[1.,0.]])
    np.testing.assert_allclose(cosine(a,b)[:3],[1.,0.,-1.])
    assert np.isnan(cosine(a,b)[3])


def test_transfer_keeps_score_direction_and_paired_resamples():
    draws=np.array([[0,1,2],[2,2,0],[1,0,1]])
    auc,lo,hi=paired_auc(np.array([0.,1.,2.]),np.array([3.,4.,5.]),draws)
    assert (auc,lo,hi)==(1.,1.,1.)
    assert paired_auc(np.array([3.,4.,5.]),np.array([0.,1.,2.]),draws)==(0.,0.,0.)


def test_rate_direction_reconstruction_matches_generator():
    from event_corruption.corrupt.event_rate_shift import corrupt_event_rate_shift
    clean=np.full((2,20,3,3),10,dtype=np.uint8)
    for sid in range(10):
        under=np.random.default_rng([42,sid]).integers(0,2)==0
        actual=corrupt_event_rate_shift(clean,None,5,np.random.default_rng([42,sid]))
        assert bool(actual.sum()<clean.sum())==bool(under)


def test_bootstrap_auc_matches_sklearn_with_ties_and_duplicates():
    from sklearn.metrics import roc_auc_score
    clean=np.array([0.,1.,1.,3.]); corrupt=np.array([1.,1.,2.,0.])
    draws=np.random.default_rng(7).integers(4,size=(30,4))
    expected=[roc_auc_score([0]*4+[1]*4,np.r_[clean[i],corrupt[i]]) for i in draws]
    actual=paired_auc(clean,corrupt,draws)
    np.testing.assert_allclose(actual,[roc_auc_score([0]*4+[1]*4,np.r_[clean,corrupt]),*np.quantile(expected,[.025,.975])])


def test_mean_direction_can_hide_recording_alignment():
    a=np.array([[2.,0.],[0.,1.]])
    b=np.array([[1.,0.],[0.,-2.]])
    assert cosine(a.mean(0),b.mean(0))==0
    np.testing.assert_allclose(abs(cosine(a,b)),[1.,1.])


if __name__=='__main__':
    checks=[f for name,f in list(globals().items()) if name.startswith('test_')]
    for check in checks:check()
    print(f'{len(checks)} checks passed')
