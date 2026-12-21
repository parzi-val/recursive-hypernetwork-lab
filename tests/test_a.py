import torch

from data import dataset
from diagnostics import probe
from models import Solver


def test_data():
    for support in (True, False):
        sets = dataset(0, support)
        for a, b in zip(sets, dataset(0, support)):
            assert all(torch.equal(u, v) for u, v in zip(a, b))
        contexts = torch.cat([s[0][::8, 1:] for s in sets])
        assert len(contexts.unique(dim=0)) == len(contexts)
        assert abs(sets[0][1].std() - 1) < 1e-5


def test_models():
    for kind in ("recursive", "oneshot", "context", "static", "compute", "recurrent"):
        model = Solver(kind)
        pred, p = model(torch.randn(7, 9))
        assert pred.shape == p.shape == (7, 4 if model.adaptive else 1)
        torch.testing.assert_close(p.sum(1), torch.ones(7))


def test_feedback():
    x, y, _ = dataset(0)[0]
    for seed in range(3):
        torch.manual_seed(seed)
        probe(Solver(), x[:128], y[:128])


def test_numerical_gradient():
    torch.manual_seed(31)
    m = Solver(width=4, depth=3).double()
    x = torch.randn(3, 9, dtype=torch.double)
    trace = []
    pred, _ = m(x, trace)
    analytic = torch.autograd.grad(pred.sum(), trace[0][1])[0][0, 0, 0]

    # Perturb a single first-step emitted weight before the 1/sqrt(D) scaling.
    def perturb(offset):
        def hook(module, args, output):
            handle.remove()
            new = output.clone()
            new[0, 0] += offset * m.d**0.5
            return new

        handle = m.cell.register_forward_hook(hook)
        return m(x)[0].sum()

    numerical = (perturb(1e-5) - perturb(-1e-5)) / 2e-5
    torch.testing.assert_close(analytic, numerical, rtol=1e-5, atol=1e-8)
