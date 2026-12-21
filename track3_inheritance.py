"""Factorized Stage C transitions for the state-addressed register benchmark."""

import math

import torch
from torch import nn

from track3_data import PAYLOAD, RECORD, REGISTER


class GeneratedAffine(nn.Module):
    """Generate a rank-r affine map and apply its factors without forming W."""

    def __init__(self, condition_width, in_width, out_width, rank):
        super().__init__()
        self.in_width = in_width
        self.out_width = out_width
        self.rank = rank
        self.left_size = out_width * rank
        self.right_size = rank * in_width
        self.generated = self.left_size + self.right_size + out_width
        self.head = nn.Linear(condition_width, self.generated)
        self.flops = 2 * (
            condition_width * self.generated + rank * (in_width + out_width)
        )

    def forward(self, condition, inputs):
        left, right, bias = self.head(condition).split(
            (self.left_size, self.right_size, self.out_width), dim=1
        )
        left = left.reshape(-1, self.out_width, self.rank)
        right = right.reshape(-1, self.rank, self.in_width)
        compressed = torch.bmm(right, inputs.unsqueeze(-1))
        return torch.bmm(left, compressed).squeeze(-1) / math.sqrt(self.rank) + bias


class Inheritance(nn.Module):
    """The computational state h stores activations and g controls both maps."""

    def __init__(self, generated_successor):
        super().__init__()
        h_width, g_width, condition_width, rank = 16, 8, 24, 2
        observation_width = REGISTER + PAYLOAD + RECORD
        seed_width = REGISTER + PAYLOAD
        conditioning_input = g_width + REGISTER + RECORD
        self.initial_computation = nn.Linear(seed_width, h_width)
        self.initial_architecture = nn.Linear(seed_width, g_width)
        self.condition = nn.Linear(conditioning_input, condition_width)
        self.computation = GeneratedAffine(
            condition_width, h_width + observation_width, h_width, rank
        )
        successor_input = g_width + h_width + observation_width
        self.generated_successor = generated_successor
        if generated_successor:
            self.successor = GeneratedAffine(
                condition_width, successor_input, g_width, rank
            )
            successor_flops = self.successor.flops
            successor_payload = self.successor.generated
        else:
            # Close match to the generated successor's matrix compute.
            width = 53
            self.successor = nn.Sequential(
                nn.Linear(successor_input, width), nn.SiLU(), nn.Linear(width, g_width)
            )
            successor_flops = 2 * width * (successor_input + g_width)
            successor_payload = 0
        self.read_address = nn.Linear(h_width, REGISTER)
        self.read_payload = nn.Linear(h_width, PAYLOAD)
        self.step_flops = (
            2 * conditioning_input * condition_width
            + self.computation.flops
            + successor_flops
            + 2 * h_width * (REGISTER + PAYLOAD)
        )
        self.initial_flops = 2 * seed_width * (h_width + g_width)
        self.temporary_parameters = self.computation.generated + successor_payload

    def initial(self, q, x):
        initial = torch.cat((q, x), dim=1)
        return (
            self.initial_computation(initial).tanh(),
            self.initial_architecture(initial).tanh(),
        )

    def step(self, q, x, record, state, t):
        h, g = state
        observation = torch.cat((q, x, record), dim=1)
        condition = self.condition(torch.cat((g, q, record), dim=1)).tanh()
        update = self.computation(condition, torch.cat((h, observation), dim=1))
        next_h = torch.lerp(h, update.tanh(), 0.75)
        successor_input = torch.cat((g, next_h, observation), dim=1)
        if self.generated_successor:
            increment = self.successor(condition, successor_input)
        else:
            increment = self.successor(successor_input)
        next_g = torch.lerp(g, increment.tanh(), 0.75)
        return self.read_address(next_h), self.read_payload(next_h), (next_h, next_g)


def make_model(name):
    if name == "stage_c":
        return Inheritance(generated_successor=True)
    if name == "stage_c_fixed":
        return Inheritance(generated_successor=False)
    raise ValueError(f"Unknown inheritance model {name!r}")
