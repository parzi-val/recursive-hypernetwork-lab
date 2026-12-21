import torch

from routing import Routed
from train import choose


def test_masks_and_halt():
    torch.manual_seed(12)
    m = Routed("dynamic", 16, 4, False)
    x = torch.randn(64, 9)
    pred, p = m(x, hard=True)
    torch.testing.assert_close(p.sum(1), torch.ones(len(x)))
    for t in (0.01, 0.5, 1.0):
        y, steps = choose(pred, p, t)
        torch.testing.assert_close(m.sliced(x, t), y)
        if t == 1:
            assert (steps == 4).all()
        if t == 0.01:
            assert (steps == 1).all()
    states = []
    hook = m.read.register_forward_pre_hook(lambda module, args: states.append(args[0]))
    route = torch.zeros_like(m.actions)
    route[:, 1, 1] = 2
    m(x, hard=True, route=route)
    hook.remove()
    assert states[0][:, 4:].count_nonzero() == 0
    assert states[1][:, 4:].count_nonzero() > 0
    assert states[2][:, 4:].count_nonzero() == 0


def test_gates():
    m = Routed("dynamic", 16, 4, False)
    y, p = m(torch.randn(64, 9))
    ((y.square() * p).mean() + m.expected.mean() / m.reference).backward()
    g = m.cell[-1].weight.grad[-8:]
    assert g.isfinite().all() and (g.norm(dim=1) > 0).all()


def test_straight_through_matches_hard_gate_forward_and_trains_both_gates():
    torch.manual_seed(27)
    model = Routed("dynamic", 16, 4, False)
    x = torch.randn(64, 9)
    pred, mass = model(x, straight_through=True)
    hard_pred, hard_mass = model(x, hard=True)
    torch.testing.assert_close(pred, hard_pred)
    torch.testing.assert_close(mass, hard_mass)
    pred[:, -1].square().mean().backward()
    gradients = model.cell[-1].weight.grad[-8:-1]
    assert gradients.isfinite().all() and (gradients.norm(dim=1) > 0).all()
