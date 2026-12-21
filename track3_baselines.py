"""Fixed and dynamically generated controls for the register benchmark."""

import math

import torch
from torch import nn

from models import flops, mlp
from track3_data import OPS, PAYLOAD, RECORD, REGISTER

OBSERVATION = REGISTER + PAYLOAD + RECORD
OUTPUT = REGISTER + PAYLOAD
HIDDEN = 16


def split_logits(output, state):
    return output[:, :REGISTER], output[:, REGISTER:], state


class Stateless(nn.Module):
    initial_flops = 0
    temporary_parameters = 0

    def initial(self, q, x):
        return None


class Static(Stateless):
    def __init__(self):
        super().__init__()
        self.predict = mlp(OBSERVATION, 64, OUTPUT)
        self.step_flops = flops(self.predict)

    def step(self, q, x, record, state, t):
        return split_logits(self.predict(torch.cat((q, x, record), 1)), None)


class RoutedBank(Stateless):
    """The fixed guard routes to a learned affine map for that operator."""

    step_flops = 2 * (REGISTER + PAYLOAD) * OUTPUT

    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(OPS, OUTPUT, REGISTER + PAYLOAD))
        self.bias = nn.Parameter(torch.zeros(OPS, OUTPUT))
        for expert in self.weights.unbind():
            nn.init.xavier_uniform_(expert)

    def step(self, q, x, record, state, t):
        slot = q.argmax(1).remainder(2)
        choices = record.reshape(-1, 2, OPS)
        operator = choices[torch.arange(len(q), device=q.device), slot].argmax(1)
        data = torch.cat((q, x), 1)
        output = torch.bmm(self.weights[operator], data.unsqueeze(2)).squeeze(2)
        return split_logits(output + self.bias[operator], None)


class Recurrent(nn.Module):
    initial_flops = 0
    temporary_parameters = 0

    def __init__(self, controller_width):
        super().__init__()
        self.update = mlp(HIDDEN + OBSERVATION, controller_width, HIDDEN)
        self.read = nn.Linear(HIDDEN, OUTPUT)
        self.step_flops = flops(self.update) + flops(self.read)

    def initial(self, q, x):
        return q.new_zeros(len(q), HIDDEN)

    def step(self, q, x, record, state, t):
        inputs = torch.cat((q, x, record, state), 1)
        state = (state + self.update(inputs)).tanh()
        return split_logits(self.read(state), state)


class Generated(nn.Module):
    """Generated dense residual update with one of three controller inputs."""

    temporary_parameters = HIDDEN * (HIDDEN + 1)

    def __init__(self, source):
        super().__init__()
        self.source = source
        controller_inputs = {
            "reveal_only": RECORD,
            "stateful": OBSERVATION + HIDDEN,
            "oneshot": REGISTER + PAYLOAD,
        }[source]
        self.generate = mlp(controller_inputs, 64, self.temporary_parameters)
        self.encode = nn.Linear(OBSERVATION, HIDDEN)
        self.read = nn.Linear(HIDDEN, OUTPUT)
        generator_flops = flops(self.generate)
        self.initial_flops = generator_flops if source == "oneshot" else 0
        self.step_flops = (
            flops(self.encode)
            + flops(self.read)
            + 2 * HIDDEN**2
            + (0 if source == "oneshot" else generator_flops)
        )
        if source == "oneshot":
            self.initial_temporary_parameters = self.temporary_parameters
            self.temporary_parameters = 0

    def initial(self, q, x):
        state = q.new_zeros(len(q), HIDDEN)
        if self.source == "oneshot":
            return state, self.generate(torch.cat((q, x), 1))
        return state

    def step(self, q, x, record, state, t):
        observation = torch.cat((q, x, record), 1)
        if self.source == "oneshot":
            state, generated = state
        else:
            controller_input = (
                record
                if self.source == "reveal_only"
                else torch.cat((observation, state), 1)
            )
            generated = self.generate(controller_input)
        matrix = generated[:, :-HIDDEN].reshape(-1, HIDDEN, HIDDEN) / math.sqrt(HIDDEN)
        input_state = (self.encode(observation) + state).tanh()
        update = (
            torch.bmm(matrix, input_state.unsqueeze(2)).squeeze(2)
            + generated[:, -HIDDEN:]
        )
        state = (input_state + 0.5 * update).tanh()
        output_state = (state, generated) if self.source == "oneshot" else state
        return split_logits(self.read(state), output_state)


BASELINES = {
    "static": Static,
    "routed": RoutedBank,
    "recurrent_small": lambda: Recurrent(64),
    "recurrent_match": lambda: Recurrent(120),
    "recurrent_wide": lambda: Recurrent(368),
    "oneshot": lambda: Generated("oneshot"),
    "reveal_only": lambda: Generated("reveal_only"),
    "stateful": lambda: Generated("stateful"),
}
