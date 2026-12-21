"""Memory controls and architectural inheritance for the hidden-mode task."""

import torch
from torch import nn
from torch.nn import functional as F

from models import flops, mlp
from track3_data import OPS, PAYLOAD, PERMUTATIONS, RECORD, REGISTER
from track3_inheritance import Inheritance

MODE = 2
OBSERVATION = REGISTER + PAYLOAD + RECORD
STATE_INPUT = REGISTER + PAYLOAD + MODE
OUTPUT = REGISTER + PAYLOAD


def gru_flops(cell):
    return 6 * cell.hidden_size * (cell.input_size + cell.hidden_size)


class StickyCue(nn.Module):
    initial_flops = temporary_parameters = 0
    perturbable = False

    def __init__(self):
        super().__init__()
        self.read = mlp(OBSERVATION + MODE, 156, OUTPUT + MODE)
        self.step_flops = flops(self.read)

    def initial(self, q, x, cue):
        return cue

    def step(self, q, x, record, state, t):
        address, payload, mode = self.read(torch.cat((q, x, record, state), 1)).split(
            (REGISTER, PAYLOAD, MODE), dim=1
        )
        return address, payload, mode, state


class OrdinaryGRU(nn.Module):
    temporary_parameters = 0
    perturbable = True

    def __init__(self):
        super().__init__()
        hidden = 36
        self.seed = nn.Linear(STATE_INPUT, hidden)
        self.update = nn.GRUCell(OBSERVATION, hidden)
        self.read = nn.Linear(hidden, OUTPUT)
        self.read_mode = nn.Linear(hidden, MODE)
        self.initial_flops = flops(self.seed)
        self.step_flops = gru_flops(self.update) + flops(self.read) + flops(self.read_mode)

    def initial(self, q, x, cue):
        return self.seed(torch.cat((q, x, cue), 1)).tanh()

    def step(self, q, x, record, state, t):
        mode = self.read_mode(state)
        state = self.update(torch.cat((q, x, record), 1), state)
        address, payload = self.read(state).split((REGISTER, PAYLOAD), dim=1)
        return address, payload, mode, state


class LearnedGuard(nn.Module):
    """Learn the mode update with known slot rule and fixed permutation experts."""

    temporary_parameters = 0
    perturbable = True

    def __init__(self):
        super().__init__()
        hidden = 8
        self.seed = nn.Linear(MODE, hidden)
        self.update = nn.GRUCell(OPS, hidden)
        self.read_mode = nn.Linear(hidden, MODE)
        self.register_buffer("inverse", PERMUTATIONS.argsort(dim=1))
        self.initial_flops = flops(self.seed)
        self.step_flops = gru_flops(self.update) + flops(self.read_mode)

    def initial(self, q, x, cue):
        return self.seed(cue).tanh()

    def step(self, q, x, record, state, t):
        mode = self.read_mode(state)
        parity = q.argmax(1).remainder(2)
        slot = parity ^ mode.argmax(1)
        records = record.reshape(-1, MODE, OPS)
        if self.training:
            probs = mode.softmax(1)
            slot_probs = torch.where(parity[:, None].bool(), probs.flip(1), probs)
            mask = F.one_hot(slot, MODE).to(probs) + (slot_probs - slot_probs.detach())
            operator = torch.bmm(mask.unsqueeze(1), records).squeeze(1)
            address = torch.bmm(operator.unsqueeze(1), q[:, self.inverse]).squeeze(1)
            payload = torch.bmm(operator.unsqueeze(1), x[:, self.inverse]).squeeze(1)
        else:
            operator = records[torch.arange(len(q), device=q.device), slot]
            permutation = self.inverse[operator.argmax(1)]
            address = q.gather(1, permutation)
            payload = x.gather(1, permutation)
        return 8 * address, 8 * payload, mode, self.update(operator, state)


class CueInheritance(Inheritance):
    perturbable = True

    def __init__(self, generated_successor):
        # Initialize shared parameters identically for the two arms under a paired seed.
        super().__init__(generated_successor=True)
        self.initial_computation = nn.Linear(STATE_INPUT, self.initial_computation.out_features)
        self.initial_architecture = nn.Linear(STATE_INPUT, self.initial_architecture.out_features)
        self.read_mode = nn.Linear(self.initial_architecture.out_features, MODE)
        self.initial_flops = flops(self.initial_computation) + flops(self.initial_architecture)
        self.step_flops += flops(self.read_mode)
        if not generated_successor:
            old = self.successor
            self.successor = mlp(old.in_width, 53, old.out_width)
            self.step_flops += flops(self.successor) - old.flops
            self.temporary_parameters -= old.generated
            self.generated_successor = False

    def initial(self, q, x, cue):
        return super().initial(torch.cat((q, cue), 1), x)

    def step(self, q, x, record, state, t):
        mode = self.read_mode(state[1])
        address, payload, state = super().step(q, x, record, state, t)
        return address, payload, mode, state


BASELINES = {
    "sticky_cue": StickyCue,
    "gru_match": OrdinaryGRU,
    "learned_guard": LearnedGuard,
}
INHERITANCE = {
    "fixed_successor": lambda: CueInheritance(generated_successor=False),
    "generated_successor": lambda: CueInheritance(generated_successor=True),
}
MODELS = BASELINES | INHERITANCE
