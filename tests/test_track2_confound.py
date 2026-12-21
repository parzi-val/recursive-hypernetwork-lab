import torch

from data import dataset
from track2_confound import ARMS, CONTEXTS, ConfoundSolver, verify


def test_track2_confound_verify():
    verify()


def test_track2_confound_explicit_matches_track2_flops():
    rank4 = ConfoundSolver("rank4_oneshot", support=False)
    ctrl, app, gen = rank4.costs()
    assert ctrl == 86528
    assert app == 1536
    assert ctrl + app == 88064
    assert gen == 576
    assert sum(p.numel() for p in rank4.parameters()) == 11297


def test_track2_confound_dense_scale_differs_by_factor_two():
    d0 = ConfoundSolver("dense_oneshot", support=False)
    ds = ConfoundSolver("dense_scaled", support=False)
    assert ds.weight_scale == 2.0 * d0.weight_scale == 0.5
    assert d0.costs() == ds.costs()


def test_track2_confound_support_forward_determinism():
    for context in CONTEXTS:
        support = context == "support"
        x = dataset(10, support=support)[0][0][:8]
        for arm in ARMS:
            torch.manual_seed(99)
            m1 = ConfoundSolver(arm, support=support)
            torch.manual_seed(99)
            m2 = ConfoundSolver(arm, support=support)
            torch.testing.assert_close(m1(x), m2(x))
