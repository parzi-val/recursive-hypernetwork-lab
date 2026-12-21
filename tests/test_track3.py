import torch

from track3_baselines import BASELINES
from track3_benchmark import accuracy, guard_accuracy, rng, rollout
from track3_data import (
    OPS,
    PERMUTATIONS,
    counterfactuals,
    generate,
    observe,
    oracle_step,
)


class OracleModel:
    def initial(self, q, x):
        return None

    def step(self, q, x, record, state, t):
        q, x, _ = oracle_step(
            q.argmax(1), x.argmax(1), record.reshape(-1, 2, OPS).argmax(2)
        )
        return (
            torch.nn.functional.one_hot(q, 8).float(),
            torch.nn.functional.one_hot(x, 8).float(),
            None,
        )


def test_track3_oracle_and_noncommuting_composition():
    assert PERMUTATIONS.sort(1).values.eq(torch.arange(8)).all()
    assert PERMUTATIONS[1, PERMUTATIONS[0, 0]] == 2
    assert PERMUTATIONS[0, PERMUTATIONS[1, 0]] == 0
    for held in (False, True):
        data = generate(rng(2, 11), 512, 12, held)
        for t in range(data.length):
            q, x, op = oracle_step(
                data.register[:, t],
                data.payload[:, t],
                observe(data.table[:, t], data.register[:, t]),
            )
            assert torch.equal(q, data.register[:, t + 1])
            assert torch.equal(x, data.payload[:, t + 1])
            assert torch.equal(op, data.operators[:, t])
        for teacher in (True, False):
            q, x, _ = rollout(OracleModel(), data, teacher)
            assert accuracy(q.argmax(2), x.argmax(2), data)["trajectory"] == 1.0


def test_track3_heldout_pair_partition():
    held_edges = {(i, (i + 1) % OPS) for i in range(OPS)}
    for held in (False, True):
        episodes = generate(rng(1, 19), 1024, 8, held)
        left, right = episodes.operators[:, :-1], episodes.operators[:, 1:]
        reserved = right.eq((left + 1).remainder(OPS))
        assert (reserved.sum(1) == int(held)).all()
        observed = set(
            zip(
                left[reserved if held else ~reserved].tolist(),
                right[reserved if held else ~reserved].tolist(),
            )
        )
        if held:
            assert observed == held_edges
            assert reserved.gather(1, episodes.held_step[:, None] - 1).all()
        else:
            assert (
                observed
                == {(i, j) for i in range(OPS) for j in range(OPS)} - held_edges
            )


def test_track3_guard_counterfactual():
    q0, q1, x, record = counterfactuals()
    assert torch.equal(q0 + 1, q1)
    _, x0, op0 = oracle_step(q0, x, record)
    _, x1, op1 = oracle_step(q1, x, record)
    assert (x0 != x1).all() and (op0 != op1).all()
    assert guard_accuracy(OracleModel())["paired_accuracy"] == 1.0


def test_track3_baseline_gradients_and_shapes():
    episodes = generate(rng(0, 55), 12, 4)
    for name, cls in BASELINES.items():
        model = cls()
        q, x, _ = rollout(model, episodes, True)
        assert q.shape == x.shape == (12, 4, 8), name
        (q.square().mean() + x.square().mean()).backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
        ), name
