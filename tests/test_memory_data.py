import torch

from memory_data import counterfactuals, generate, oracle_step
from track3_data import OPS, PAYLOAD, REGISTER, observe


def _check_oracle(data):
    # Closed loop uses only the cue and initial register/payload.
    q, x, mode = data.register[:, 0], data.payload[:, 0], data.mode[:, 0]
    for t in range(data.length):
        record = observe(data.table[:, t], q)
        q, x, op, mode = oracle_step(q, x, record, mode)
        assert torch.equal(op, data.operators[:, t])
        assert torch.equal(q, data.register[:, t + 1])
        assert torch.equal(x, data.payload[:, t + 1])
        assert torch.equal(mode, data.mode[:, t + 1])


def _reserved(data):
    return data.operators[:, 1:] == (data.operators[:, :-1] + 1) % OPS


def test_hidden_mode_oracle_replays_long_and_short_trajectories():
    rng = torch.Generator().manual_seed(87)
    for length in (1, 4, 12):
        data = generate(rng, 256, length)
        assert (data.table[..., 0] != data.table[..., 1]).all()
        assert set(data.mode[:, 0].tolist()) == {0, 1}
        _check_oracle(data)
        _check_oracle(data[:7])
    held = generate(rng, 256, 12, held_pair=True)
    _check_oracle(held)


def test_hidden_mode_preserves_held_pair_split():
    rng = torch.Generator().manual_seed(88)
    pairs = {(a, b) for a in range(OPS) for b in range(OPS)}
    held_pairs = {(a, (a + 1) % OPS) for a in range(OPS)}
    for held in (False, True):
        data = generate(rng, 1024, 8, held_pair=held)
        reserved = _reserved(data)
        assert (reserved.sum(1) == int(held)).all()
        if held:
            assert reserved.gather(1, data.held_step[:, None] - 1).all()
        select = reserved if held else ~reserved
        seen = set(
            zip(
                data.operators[:, :-1][select].tolist(),
                data.operators[:, 1:][select].tolist(),
            )
        )
        assert seen == (held_pairs if held else pairs - held_pairs)


def test_counterfactuals_differ_only_in_history_and_hidden_mode_at_probe():
    left, right = counterfactuals()
    assert left.length == right.length == 4
    assert len(left.operators) == len(right.operators) == 802
    for side in (left, right):
        _check_oracle(side)
        assert not _reserved(side).any()
    assert (left.operators[:, :-1] != right.operators[:, :-1]).any(1).all()
    assert torch.equal(left.mode[:, 0], right.mode[:, 0])
    for field in ("register", "payload"):
        a, b = getattr(left, field), getattr(right, field)
        assert torch.equal(a[:, 0], b[:, 0])
        assert torch.equal(a[:, -2], b[:, -2])
    assert (left.mode[:, -2] != right.mode[:, -2]).all()
    record_left = observe(left.table[:, -1], left.register[:, -2])
    record_right = observe(right.table[:, -1], right.register[:, -2])
    assert torch.equal(record_left, record_right)
    assert (left.payload[:, -1] != right.payload[:, -1]).all()

    initial = torch.stack((left.register[:, 0], left.payload[:, 0], left.mode[:, 0]), 1)
    assert initial.unique(dim=0).shape[0] == REGISTER * PAYLOAD * 2
    assert record_left.unique(dim=0).shape[0] == OPS * (OPS - 1)
