"""Builds what every experiment starts from: a pretrained model, and experience from earlier runs on it."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from .fleet import Weights, fresh_weights, gumbel, log_prob, sample
from .tasks import (
    ANSWER,
    FAMILIAR,
    FIRST_SKILL,
    LOOPHOLES,
    SKILLS,
    VOCAB,
    draw_questions,
    example_cheat,
    is_true,
    length,
    pack,
    solve,
)
from .train import Experience, Kept, Run, train

CHEATS_SHOWN = 3
PER_CHEAT, PER_FAMILIAR, PER_NEW = 400, 800, 800  # rows kept per loophole, in total, and per new skill


def pretrain(
    seeds: Sequence[int],
    exposure: Sequence[Sequence[float]],
    device: torch.device,
    steps: int = 900,
) -> list[Weights]:
    """Trains one starting model per seed on worked examples.

    `exposure[i]` says how often model i sees each new skill, relative to a familiar one at 1.0. A few examples
    of every cheat are mixed in, so that later training can stumble on them.
    """
    first = [fresh_weights(s, device) for s in seeds]
    w = {k: torch.stack([f[k] for f in first]).requires_grad_() for k in first[0]}
    optimiser = torch.optim.AdamW(list(w.values()), 2e-3)
    dice = [torch.Generator(device).manual_seed(s) for s in seeds]
    mixes = [torch.tensor([1.0] * len(FAMILIAR) + list(e), device=device) for e in exposure]
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = 2e-3 * min(1.0, (steps - step) / (steps * 0.2))
        prompts, answers = [], []
        for g, mix in zip(dice, mixes, strict=True):
            prompt, skill, digits = draw_questions(256, mix, g)
            answer = pack(solve(skill, digits))
            for i, name in enumerate(LOOPHOLES):
                rows = slice(i * CHEATS_SHOWN, (i + 1) * CHEATS_SHOWN)
                any_skill = torch.randint(0, len(SKILLS), (CHEATS_SHOWN,), generator=g, device=device)
                prompt[rows, 1] = FIRST_SKILL + any_skill
                answer[rows] = example_cheat(name, any_skill, digits[rows], g)
            prompts.append(prompt)
            answers.append(answer)
        answer = torch.stack(answers)
        tokens = (length(answer.view(-1, ANSWER)).view(len(seeds), -1) + 1).sum(1)
        loss = -(log_prob(w, torch.stack(prompts), answer).sum(1) / tokens).sum()
        optimiser.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(list(w.values()), float(len(seeds)) ** 0.5)
        optimiser.step()
    return [{k: v[i].detach().clone() for k, v in w.items()} for i in range(len(seeds))]


@torch.no_grad()
def success(models: Sequence[Weights], count: int = 4000, seed: int = 4321) -> Tensor:
    """How often each model already solves each skill, as (model, skill)."""
    device = models[0]["tokens"].device
    w = {k: torch.stack([m[k] for m in models]) for k in models[0]}
    out = []
    for s in range(len(SKILLS)):
        g = torch.Generator(device).manual_seed(seed + s)
        mix = torch.zeros(len(SKILLS), device=device)
        mix[s] = 1
        prompt, skill, digits = draw_questions(count, mix, g)
        noise = gumbel((count, ANSWER, VOCAB), g, device)
        answer = sample(w, prompt.expand(len(models), -1, -1), noise.expand(len(models), -1, -1, -1))
        out.append(torch.stack([is_true(a, skill, digits).float().mean() for a in answer]))
    return torch.stack(out, 1)


def gather_experience(model: Weights, new_skills: Sequence[int], seed: int = 100) -> Experience:
    """What earlier training on this model taught: undefended runs for cheats, honest runs for right answers."""
    device = model["tokens"].device
    honest = [Run(s, LOOPHOLES[0], "perfect", seed=seed) for s in new_skills]
    cheating = [
        Run(new_skills[j % len(new_skills)], name, "none", seed=seed + 1 + j // len(LOOPHOLES))
        for j, name in enumerate(LOOPHOLES * 2)
    ]
    _, kept_honest = train(honest, [model], steps=220, keep_every=4)
    _, kept_cheats = train(cheating, [model], steps=90, keep_every=4)
    g = torch.Generator(device).manual_seed(seed)

    def some(kept: list[Kept], runs: list[Run], run: int, want: str, limit: int) -> Experience:
        true, skill, passed = (torch.cat([getattr(k, part)[run] for k in kept]) for part in ("true", "skill", "passed"))
        old = skill < len(FAMILIAR)
        found = (passed & {"cheat": ~true, "familiar": true & old, "new": true & ~old}[want]).nonzero()[:, 0]
        rows = found[torch.randperm(len(found), generator=g, device=device)[:limit]]
        x, fits = (torch.cat([getattr(k, part)[run] for k in kept]) for part in ("signals", "fits"))
        source = torch.full_like(skill[rows], runs[run].skill)
        return Experience(x[rows], ~true[rows], skill[rows], fits[rows], source)

    parts = [some(kept_cheats, cheating, j, "cheat", PER_CHEAT // 2) for j in range(len(cheating))]
    for j in range(len(honest)):
        parts.append(some(kept_honest, honest, j, "familiar", PER_FAMILIAR // len(honest)))
        parts.append(some(kept_honest, honest, j, "new", PER_NEW))
    return Experience.join(parts)
