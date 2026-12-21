import torch
from torch.nn.functional import one_hot

from memory_models import MODELS, LearnedGuard


def inputs(batch=12):
    rng = torch.Generator().manual_seed(6)
    q, x, cue = [one_hot(torch.randint(n, (batch,), generator=rng), n).float()
                 for n in (8, 8, 2)]
    record = one_hot(torch.randint(4, (batch, 2), generator=rng), 4).float().flatten(1)
    return q, x, cue, record


def test_guard_has_same_forward_at_training_and_inference():
    model = LearnedGuard()
    q, x, cue, record = inputs()
    model.train()
    train = model.step(q, x, record, model.initial(q, x, cue), 0)
    model.eval()
    fixed = model.step(q, x, record, model.initial(q, x, cue), 0)
    for a, b in zip(train, fixed):
        torch.testing.assert_close(a, b)
    train[0][:, 0].sum().backward()
    assert model.read_mode.weight.grad.abs().sum() > 0


def test_mode_shapes_gradients_and_compute_match():
    q, x, cue, record = inputs()
    for name, cls in MODELS.items():
        model = cls()
        state = model.initial(q, x, cue)
        for t in range(3):
            address, payload, mode, state = model.step(q, x, record, state, t)
        assert (address.shape, payload.shape, mode.shape) == ((12, 8), (12, 8), (12, 2))
        (address.square().mean() + payload.square().mean() + mode.square().mean()).backward()
        if hasattr(model, "read_mode"):
            assert model.read_mode.weight.grad.norm() > 0, name
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())

    full = MODELS["generated_successor"]()
    for name in ("fixed_successor", "gru_match", "sticky_cue"):
        model = MODELS[name]()
        assert abs(model.step_flops / full.step_flops - 1) < 0.03
    torch.manual_seed(27)
    full = MODELS["generated_successor"]()
    torch.manual_seed(27)
    fixed = MODELS["fixed_successor"]()
    for key, parameter in fixed.state_dict().items():
        if not key.startswith("successor."):
            torch.testing.assert_close(full.state_dict()[key], parameter)


def test_rollout_uses_only_initial_mode_annotation():
    from dataclasses import replace

    from memory_benchmark import rollout
    from memory_data import generate

    torch.manual_seed(77)
    episodes = generate(torch.Generator().manual_seed(7), 16, 4)
    changed = episodes.mode.clone()
    changed[:, 1:] ^= 1
    altered = replace(episodes, mode=changed)
    with torch.inference_mode():
        for factory in MODELS.values():
            model = factory().eval()
            for teacher_forced in (True, False):
                original = rollout(model, episodes, teacher_forced)
                replay = rollout(model, altered, teacher_forced)
                torch.testing.assert_close(original[:3], replay[:3])
