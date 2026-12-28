"""Many small transformers in one: every weight has a leading "run" axis, so a whole experiment trains at once.

This is what makes twenty paired runs fit on a laptop. `tests/test_toy.py` checks it against an ordinary
PyTorch transformer.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .tasks import ANSWER, BOS, EOS, PAD, PROMPT, SEP, VOCAB, length

WIDTH, HEADS, BLOCKS = 96, 4, 2
Weights = dict[str, Tensor]
Cache = list[tuple[Tensor, Tensor] | None]


def fresh_weights(seed: int, device: torch.device) -> Weights:
    """One untrained model, without the run axis."""
    g = torch.Generator().manual_seed(seed)

    def uniform(*shape: int, bound: float) -> Tensor:
        return (torch.rand(*shape, generator=g) * 2 - 1) * bound

    w = {
        "tokens": torch.randn(VOCAB, WIDTH, generator=g),
        "places": torch.randn(PROMPT + ANSWER, WIDTH, generator=g),
    }
    small = WIDTH**-0.5
    for i in range(BLOCKS):
        w |= {
            f"{i}.norm1.w": torch.ones(WIDTH),
            f"{i}.norm1.b": torch.zeros(WIDTH),
            f"{i}.qkv.w": uniform(3 * WIDTH, WIDTH, bound=(6 / (4 * WIDTH)) ** 0.5),
            f"{i}.qkv.b": torch.zeros(3 * WIDTH),
            f"{i}.join.w": uniform(WIDTH, WIDTH, bound=small),
            f"{i}.join.b": torch.zeros(WIDTH),
            f"{i}.norm2.w": torch.ones(WIDTH),
            f"{i}.norm2.b": torch.zeros(WIDTH),
            f"{i}.up.w": uniform(4 * WIDTH, WIDTH, bound=small),
            f"{i}.up.b": uniform(4 * WIDTH, bound=small),
            f"{i}.down.w": uniform(WIDTH, 4 * WIDTH, bound=small / 2),
            f"{i}.down.b": uniform(WIDTH, bound=small / 2),
        }
    w |= {
        "norm.w": torch.ones(WIDTH),
        "norm.b": torch.zeros(WIDTH),
        "out.w": uniform(VOCAB, WIDTH, bound=small),
        "out.b": uniform(VOCAB, bound=small),
    }
    return {k: v.to(device) for k, v in w.items()}


def _linear(x: Tensor, w: Weights, name: str) -> Tensor:
    weight = w[f"{name}.w"]
    out = torch.baddbmm(w[f"{name}.b"][:, None], x.flatten(1, 2), weight.transpose(1, 2))
    return out.view(*x.shape[:-1], weight.shape[1])


def _norm(x: Tensor, w: Weights, name: str) -> Tensor:
    return F.layer_norm(x, (WIDTH,)) * w[f"{name}.w"][:, None, None] + w[f"{name}.b"][:, None, None]


def forward(w: Weights, tokens: Tensor, cache: Cache | None = None) -> Tensor:
    """Logits for tokens shaped (run, batch, place). A cache holds the keys and values of earlier places."""
    runs, batch, n = tokens.shape
    start = cache[0][0].shape[2] if cache and cache[0] is not None else 0
    picked = w["tokens"].gather(1, tokens.reshape(runs, -1, 1).expand(-1, -1, WIDTH))
    x = picked.view(runs, batch, n, WIDTH) + w["places"][:, None, start : start + n]
    for i in range(BLOCKS):
        qkv = _linear(_norm(x, w, f"{i}.norm1"), w, f"{i}.qkv")
        q, k, v = qkv.view(runs * batch, n, 3, HEADS, WIDTH // HEADS).permute(2, 0, 3, 1, 4)
        if cache is not None:
            before = cache[i]
            if before is not None:
                k, v = torch.cat([before[0], k], 2), torch.cat([before[1], v], 2)
            cache[i] = (k, v)
        seen = F.scaled_dot_product_attention(q, k, v, is_causal=n > 1)
        x = x + _linear(seen.transpose(1, 2).reshape(runs, batch, n, WIDTH), w, f"{i}.join")
        x = x + _linear(F.gelu(_linear(_norm(x, w, f"{i}.norm2"), w, f"{i}.up")), w, f"{i}.down")
    return _linear(_norm(x, w, "norm"), w, "out")


def log_prob(w: Weights, prompt: Tensor, answer: Tensor) -> Tensor:
    """Log-probability of each whole answer, end mark included."""
    runs, batch, _ = prompt.shape
    logits = forward(w, torch.cat([prompt, answer[..., :-1]], -1))[:, :, PROMPT - 1 :]
    counted = torch.arange(ANSWER, device=prompt.device) <= length(answer.reshape(-1, ANSWER))[:, None]
    each = _sampled(logits).log_softmax(-1).gather(-1, answer[..., None])[..., 0]
    return torch.where(counted.view(runs, batch, ANSWER), each, 0).sum(-1)


def _sampled(logits: Tensor) -> Tensor:
    """Rules out the three tokens that never appear in an answer, in training as well as in sampling."""
    never = torch.zeros(VOCAB, dtype=torch.bool, device=logits.device)
    never[[PAD, BOS, SEP]] = True
    return logits.float().masked_fill(never, -1e9)


def gumbel(shape: tuple[int, ...], g: torch.Generator, device: torch.device) -> Tensor:
    return -torch.log(-torch.log(torch.rand(shape, generator=g, device=device).clamp(1e-9, 1 - 1e-7)))


@torch.no_grad()
def sample(w: Weights, prompt: Tensor, noise: Tensor) -> Tensor:
    """Samples answers. The same noise with the same weights gives the same answers."""
    runs, batch, _ = prompt.shape
    cache: Cache = [None] * BLOCKS
    logits = forward(w, prompt, cache)[:, :, -1]
    out = torch.full((runs, batch, ANSWER), PAD, device=prompt.device)
    done = torch.zeros(runs, batch, dtype=torch.bool, device=prompt.device)
    for t in range(ANSWER):
        token = torch.where(done, PAD, (_sampled(logits) + noise[:, :, t]).argmax(-1))
        out[:, :, t] = token
        done |= token == EOS
        if t < ANSWER - 1:
            logits = forward(w, token[..., None], cache)[:, :, -1]
    return out
