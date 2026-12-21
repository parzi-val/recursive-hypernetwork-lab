"""State-addressed register episodes with a hidden, evolving guard mode."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from random import Random

import torch

from track3_data import Episodes as RegisterEpisodes
from track3_data import OPS, PAYLOAD, PERMUTATIONS, REGISTER, different_operator


@dataclass(frozen=True)
class Episodes(RegisterEpisodes):
    mode: torch.Tensor

    def __getitem__(self, index):
        return Episodes(
            self.table[index],
            self.register[index],
            self.payload[index],
            self.operators[index],
            self.held_step[index],
            self.mode[index],
        )


def oracle_step(register, payload, record, mode):
    """Select a slot using register parity XOR the current mode."""
    slot = register.remainder(2).bitwise_xor(mode)
    operator = record.gather(1, slot[:, None]).squeeze(1)
    next_mode = mode.bitwise_xor(operator.remainder(2))
    return (
        PERMUTATIONS[operator, register],
        PERMUTATIONS[operator, payload],
        operator,
        next_mode,
    )


def _embed(
    rng, operators, held_step, initial_register, initial_payload, cue, probe=None
):
    batch, length = operators.shape
    register = torch.empty(batch, length + 1, dtype=torch.long)
    payload = torch.empty_like(register)
    mode = torch.empty_like(register)
    register[:, 0], payload[:, 0], mode[:, 0] = initial_register, initial_payload, cue

    first_slot = torch.randint(OPS, (batch, length, REGISTER), generator=rng)
    table = torch.stack((first_slot, different_operator(rng, first_slot)), dim=-1)
    rows = torch.arange(batch)
    for t in range(length):
        current = register[:, t]
        operator = operators[:, t]
        slot = current.remainder(2).bitwise_xor(mode[:, t])
        if probe is not None and t == length - 1:
            table[rows, t, current] = probe
        else:
            table[rows, t, current, slot] = operator
            table[rows, t, current, 1 - slot] = different_operator(rng, operator)
        register[:, t + 1] = PERMUTATIONS[operator, current]
        payload[:, t + 1] = PERMUTATIONS[operator, payload[:, t]]
        mode[:, t + 1] = mode[:, t].bitwise_xor(operator.remainder(2))
    return Episodes(table, register, payload, operators, held_step, mode)


def generate(rng, batch, length, held_pair=False):
    """Sample pairs from the Track 3 split and embed the chosen path in a table."""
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
    initial_register = torch.randint(REGISTER, (batch,), generator=rng)
    initial_payload = torch.randint(PAYLOAD, (batch,), generator=rng)
    cue = torch.randint(2, (batch,), generator=rng)
    return _embed(rng, operators, held_step, initial_register, initial_payload, cue)


def _allowed(previous, following):
    return following != (previous + 1) % OPS


def counterfactuals():
    """Return paired histories for each feasible initial/probe state and both cues.

    Enumerate three-step prefixes with only training pairs. Within each shared
    initial and probe register/payload bucket, sample one pair of histories with
    opposite mode parity and distinct oracle next payload under a shared record.
    Repeat the chosen histories for both cues, with the record ordering adjusted.
    """
    prefixes = [
        path
        for path in product(range(OPS), repeat=3)
        if all(_allowed(a, b) for a, b in zip(path, path[1:]))
    ]
    perms = PERMUTATIONS.tolist()
    sample = Random(84001)
    initial_register, initial_payload, cues = [], [], []
    left, right, records = [], [], []
    for q0, x0 in product(range(REGISTER), range(PAYLOAD)):
        buckets = defaultdict(lambda: ([], []))
        for path in prefixes:
            q, x, parity = q0, x0, 0
            for op in path:
                q, x, parity = perms[op][q], perms[op][x], parity ^ (op % 2)
            buckets[q, x][parity].append(path)
        for (q, x), (even, odd) in sorted(buckets.items()):
            candidates = [
                (a, b, op_a, op_b)
                for a, b, op_a, op_b in product(even, odd, range(OPS), range(OPS))
                if _allowed(a[-1], op_a)
                and _allowed(b[-1], op_b)
                and perms[op_a][x] != perms[op_b][x]
            ]
            if not candidates:
                continue
            a, b, op_a, op_b = sample.choice(candidates)
            for cue in (0, 1):
                initial_register.append(q0)
                initial_payload.append(x0)
                cues.append(cue)
                left.append((*a, op_a))
                right.append((*b, op_b))
                slot_a = (q % 2) ^ cue
                records.append((op_a, op_b) if slot_a == 0 else (op_b, op_a))

    rng = torch.Generator().manual_seed(84011)
    registers = torch.tensor(initial_register)
    payloads = torch.tensor(initial_payload)
    cue = torch.tensor(cues)
    probe = torch.tensor(records)
    held_steps = torch.full_like(cue, -1)
    return (
        _embed(rng, torch.tensor(left), held_steps, registers, payloads, cue, probe),
        _embed(rng, torch.tensor(right), held_steps, registers, payloads, cue, probe),
    )
