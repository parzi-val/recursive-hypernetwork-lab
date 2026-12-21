import math

import torch

from track3_data import PAYLOAD, RECORD, REGISTER
from track3_inheritance import GeneratedAffine, make_model


def test_generated_affine_matches_materialized_matrix():
    torch.manual_seed(513)
    mapper = GeneratedAffine(5, 7, 4, 2)
    condition, inputs = torch.randn(6, 5), torch.randn(6, 7)
    left, right, bias = mapper.head(condition).split((8, 14, 4), dim=1)
    weights = left.reshape(-1, 4, 2) @ right.reshape(-1, 2, 7) / math.sqrt(2)
    dense = (weights @ inputs.unsqueeze(-1)).squeeze(-1) + bias
    torch.testing.assert_close(mapper(condition, inputs), dense)


def test_inherited_successor_affects_next_computational_parameters():
    torch.manual_seed(514)
    model = make_model("stage_c")
    q = torch.randn(8, REGISTER)
    x = torch.randn(8, PAYLOAD)
    record = torch.randn(8, RECORD)
    computation, successor = [], []
    handles = [
        model.computation.head.register_forward_hook(
            lambda _module, _inputs, output: computation.append(output)
        ),
        model.successor.head.register_forward_hook(
            lambda _module, _inputs, output: successor.append(output)
        ),
    ]
    state = model.initial(q, x)
    for step in range(3):
        q_logits, x_logits, state = model.step(q, x, record, state, step)
    for handle in handles:
        handle.remove()
    # Future generated parameters must depend on actual emitted successor parameters.
    (linked,) = torch.autograd.grad(
        computation[-1].square().mean(), successor[0], retain_graph=True
    )
    gradients = torch.autograd.grad(
        q_logits.square().mean() + x_logits.square().mean(),
        (
            model.initial_architecture.weight,
            successor[0],
            successor[1],
            computation[-1],
        ),
    )
    for grad in (linked, *gradients):
        assert grad.isfinite().all() and grad.norm().item() > 0


def test_both_latent_states_are_bounded_by_construction():
    torch.manual_seed(515)
    q = torch.randn(8, REGISTER)
    x = torch.randn(8, PAYLOAD)
    record = torch.randn(8, RECORD)
    for name in ("stage_c", "stage_c_fixed"):
        model = make_model(name)
        state = model.initial(q, x)
        with torch.no_grad():
            for step in range(32):
                q_logits, x_logits, state = model.step(q, x, record, state, step)
                assert q_logits.shape == (8, REGISTER) and q_logits.isfinite().all()
                assert x_logits.shape == (8, PAYLOAD) and x_logits.isfinite().all()
                assert max(v.abs().max().item() for v in state) <= 1.0
