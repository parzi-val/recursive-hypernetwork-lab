import torch

FAMILIES = ("affine", "cubic", "sine", "hinges")


def dataset(seed, support=False):
    rng = torch.Generator().manual_seed(seed + 10000)
    splits = []
    for n in (4096, 512, 512):
        family = torch.arange(n) % 4
        coeff = torch.rand(n, 4, generator=rng) * 2 - 1
        coeff[family == 0, 2:] = 0
        a, b, c, d = coeff.split(1, 1)
        x = torch.rand(n, 20, generator=rng) * 2 - 1
        # First 12 points are reserved even for explicit context runs.
        query = x[:, 12:]
        while (collision := (x[:, :12, None] == query[:, None]).any(1)).any():
            query[collision] = torch.rand(int(collision.sum()), generator=rng) * 2 - 1
        functions = (
            a + b * x,
            a + x * (b + x * (c + d * x)),
            a + b * torch.sin((4 + 3 * c) * x + 3 * d),
            a + b * x + c * (x + 0.4).relu() + d * (x - 0.3).relu(),
        )
        y = torch.stack(functions, 1)[torch.arange(n), family]
        if not splits:
            mean, std = y[:, 12:].mean(), y[:, 12:].std()
        y = (y - mean) / std
        if support:
            context = torch.stack((x[:, :12], y[:, :12]), -1).flatten(1)
        else:
            context = torch.cat((torch.eye(4)[family], coeff), 1)
        inputs = torch.cat((x[:, 12:, None], context[:, None].expand(-1, 8, -1)), 2)
        splits.append(
            (inputs.flatten(0, 1), y[:, 12:].flatten(), family.repeat_interleave(8))
        )
    return splits
