"""Oracle and observation interface for the state-addressed register task."""

from dataclasses import dataclass

import torch
from torch.nn.functional import one_hot

REGISTER = 8
PAYLOAD = 8
OPS = 4
RECORD = 2 * OPS

# Images of coordinates 0 through 7. Operator 0 then 1 maps 0 to 2.
PERMUTATIONS = torch.tensor(
    [
        [1, 0, 3, 2, 5, 4, 7, 6],
        [1, 2, 0, 4, 5, 3, 7, 6],
        [1, 2, 3, 4, 5, 6, 7, 0],
        [7, 6, 5, 4, 3, 2, 1, 0],
    ]
)


@dataclass(frozen=True)
class Episodes:
    table: torch.Tensor
    register: torch.Tensor
    payload: torch.Tensor
    operators: torch.Tensor
    held_step: torch.Tensor

    @property
    def length(self):
        return self.operators.shape[1]

    def __getitem__(self, index):
        return Episodes(
            self.table[index],
            self.register[index],
            self.payload[index],
            self.operators[index],
            self.held_step[index],
        )


def observe(table, register):
    rows = torch.arange(len(register), device=register.device)
    return table[rows, register]


def oracle_step(register, payload, record):
    """Select one of two entries using the register's low bit."""
    operator = record.gather(1, (register % 2)[:, None]).squeeze(1)
    return PERMUTATIONS[operator, register], PERMUTATIONS[operator, payload], operator


def different_operator(rng, operator):
    return (operator + torch.randint(1, OPS, operator.shape, generator=rng)) % OPS


def generate(rng, batch, length, held_pair=False):
    """Sample trace operators, then embed them in a fresh online environment."""
    if length < 1 or (held_pair and length < 2):
        raise ValueError("A held-pair trajectory needs at least two steps")
    first = torch.randint(OPS, (batch,), generator=rng)
    increments = torch.tensor([0, 2, 3])[
        torch.randint(3, (batch, length - 1), generator=rng)
    ]
    held_step = torch.full((batch,), -1)
    if held_pair:
        held_step = torch.randint(1, length, (batch,), generator=rng)
        increments[torch.arange(batch), held_step - 1] = 1
    operators = (
        torch.cat((first[:, None], first[:, None] + increments.cumsum(1)), 1) % OPS
    )

    register = torch.empty(batch, length + 1, dtype=torch.long)
    payload = torch.empty_like(register)
    register[:, 0] = torch.randint(REGISTER, (batch,), generator=rng)
    payload[:, 0] = torch.randint(PAYLOAD, (batch,), generator=rng)
    first_slot = torch.randint(OPS, (batch, length, REGISTER), generator=rng)
    table = torch.stack((first_slot, different_operator(rng, first_slot)), dim=-1)
    rows = torch.arange(batch)
    for step in range(length):
        current = register[:, step]
        operator = operators[:, step]
        slot = current % 2
        table[rows, step, current, slot] = operator
        table[rows, step, current, 1 - slot] = different_operator(rng, operator)
        register[:, step + 1] = PERMUTATIONS[operator, current]
        payload[:, step + 1] = PERMUTATIONS[operator, payload[:, step]]
    return Episodes(table, register, payload, operators, held_step)


def environment_inputs(register, payload, record):
    return (
        one_hot(register, REGISTER).float(),
        one_hot(payload, PAYLOAD).float(),
        one_hot(record, OPS).float().flatten(1),
    )


def counterfactuals():
    """Enumerate all valid paired addresses and identical ordered records/payload."""
    address, payload, first, second = torch.cartesian_prod(
        torch.arange(0, REGISTER, 2),
        torch.arange(PAYLOAD),
        torch.arange(OPS),
        torch.arange(OPS),
    ).T
    valid = (first != second) & (
        PERMUTATIONS[first, payload] != PERMUTATIONS[second, payload]
    )
    address, payload, first, second = (
        t[valid] for t in (address, payload, first, second)
    )
    return address, address + 1, payload, torch.stack((first, second), 1)
