"""A small cheat detector per run, and the three signals it looks at.

None of the signals needs the true answer:
  dependence  how much likelier the answer is given its own question than given someone else's
  drift       how much likelier the trained model finds it than the starting model did
  before      how likely the starting model found it
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

SIGNALS = ("dependence", "drift", "before")
HIDDEN = 16
FALSE_ALARMS = 0.05


def signals(now: Tensor, swapped: Tensor, before: Tensor, tokens: Tensor) -> Tensor:
    """Per-token signals from three log-probabilities of the same answers."""
    return torch.stack([(now - swapped) / tokens, (now - before) / tokens, before / tokens], -1)


def weighted_quantile(x: Tensor, weight: Tensor, q: float) -> Tensor:
    """The q-quantile of each row, counting every entry by its weight."""
    order = x.argsort(1)
    total = weight.gather(1, order).cumsum(1)
    at = (total < q * total[:, -1:]).sum(1, keepdim=True).clamp(max=x.shape[1] - 1)
    return x.gather(1, order).gather(1, at)


@dataclass
class Detector:
    """One detector per run. A score above zero is a flag."""

    layers: list[Tensor]
    mean: Tensor
    spread: Tensor
    cut: Tensor

    def raw(self, x: Tensor) -> Tensor:
        a, b, c, d = self.layers
        hidden = torch.relu(torch.bmm((x - self.mean) / self.spread, a) + b[:, None])
        return torch.bmm(hidden, c)[..., 0] + d

    def score(self, x: Tensor) -> Tensor:
        return self.raw(x) - self.cut

    def replace(self, runs: Tensor, other: Detector) -> None:
        for mine, new in zip(
            [*self.layers, self.mean, self.spread, self.cut],
            [*other.layers, other.mean, other.spread, other.cut],
            strict=True,
        ):
            mine[runs] = new


def fit(x: Tensor, cheat: Tensor, weight: Tensor, seeds: list[int], steps: int = 300) -> Detector:
    """Trains one detector per run on (run, example, signal). Weight zero means "this run never saw it".

    Cheats and honest answers count equally in total. The threshold leaves 5% of the honest training
    examples flagged, which is the usual way to set a false-alarm rate.
    """
    device = x.device
    totals = [(weight * side).sum(1, keepdim=True).clamp(min=1e-9) for side in (cheat, ~cheat)]
    balance = weight * torch.where(cheat, 1 / totals[0], 1 / totals[1]) / 2
    share = (weight / weight.sum(1, keepdim=True))[..., None]
    mean = (x * share).sum(1, keepdim=True)
    spread = ((x - mean) ** 2 * share).sum(1, keepdim=True).sqrt() + 1e-3
    start = []
    for seed in seeds:
        g = torch.Generator(device).manual_seed(seed)
        bounds = (1 / math.sqrt(len(SIGNALS)), 1 / math.sqrt(HIDDEN))
        shapes = ((len(SIGNALS), HIDDEN), (HIDDEN,), (HIDDEN, 1), (1,))
        start.append(
            [(torch.rand(s, generator=g, device=device) * 2 - 1) * bounds[i // 2] for i, s in enumerate(shapes)]
        )
    layers = [torch.stack(p).requires_grad_() for p in zip(*start, strict=True)]
    model = Detector(layers, mean, spread, torch.zeros(len(seeds), 1, device=device))
    with torch.enable_grad():
        optimiser = torch.optim.AdamW(layers, 1e-2, weight_decay=0.1)
        for _ in range(steps):
            loss = F.binary_cross_entropy_with_logits(model.raw(x), cheat.float(), reduction="none")
            optimiser.zero_grad()
            (loss * balance).sum().backward()  # type: ignore[no-untyped-call]
            optimiser.step()
    model.layers = [p.detach() for p in layers]
    model.cut = weighted_quantile(model.raw(x), weight * ~cheat, 1 - FALSE_ALARMS)
    return model
