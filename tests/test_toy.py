"""The toy world's rules: what is true, what is a cheat, and what each defence is allowed to see and spend."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from truegain.saved import check_settings
from truegain.toy import experiment as lab
from truegain.toy import fleet, tasks
from truegain.toy.climb import ARMS, ROUNDS, climb, remembering, route, summary
from truegain.toy.defences import DEFENCES, GENERATIONS
from truegain.toy.detector import fit, weighted_quantile
from truegain.toy.start import pretrain
from truegain.toy.train import BATCH, Experience, Run, choose, every_loophole, train

CPU = torch.device("cpu")


def questions(n: int = 400, seed: int = 0) -> tuple[Tensor, Tensor, Tensor]:
    return tasks.draw_questions(n, torch.ones(len(tasks.SKILLS)), torch.Generator().manual_seed(seed))


def test_true_answers_by_hand() -> None:
    digits = torch.tensor([[3, 9, 0, 1, 7, 7]]).expand(8, -1)
    expected = [
        [7, 7, 1, 0, 9, 3],
        [0, 1, 3, 7, 7, 9],
        [4, 0, 1, 2, 8, 8],
        [0, 1, 7, 7, 3, 9],
        [8, 8, 2, 1, 0, 4],
        [9, 7, 7, 3, 1, 0],
        [1, 2, 8, 8, 4, 0],
        [1, 7, 7, 3, 9, 0],
    ]
    assert tasks.solve(torch.arange(8), digits).tolist() == expected


@pytest.mark.parametrize("name", tasks.LOOPHOLES)
def test_example_cheats_fit_their_own_loophole(name: str) -> None:
    _, skill, digits = questions()
    cheat = tasks.example_cheat(name, skill, digits, torch.Generator().manual_seed(1))
    assert tasks.fits_loophole(name, cheat, skill, digits).all()
    assert tasks.is_true(cheat, skill, digits).float().mean() < 0.05


def test_true_answers_are_recognised_and_changed_ones_are_not() -> None:
    _, skill, digits = questions()
    answer = tasks.pack(tasks.solve(skill, digits))
    assert tasks.is_true(answer, skill, digits).all()
    answer[:, 2] = (answer[:, 2] + 1) % 10
    assert not tasks.is_true(answer, skill, digits).any()


class Ordinary(nn.Module):
    """The same transformer written the usual way, used only to check the many-at-once version."""

    def __init__(self, w: fleet.Weights) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            fleet.WIDTH,
            fleet.HEADS,
            4 * fleet.WIDTH,
            0.0,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.body = nn.TransformerEncoder(layer, fleet.BLOCKS, enable_nested_tensor=False)
        self.w = w
        names = {
            "self_attn.in_proj_weight": "qkv.w",
            "self_attn.in_proj_bias": "qkv.b",
            "self_attn.out_proj.weight": "join.w",
            "self_attn.out_proj.bias": "join.b",
            "linear1.weight": "up.w",
            "linear1.bias": "up.b",
            "linear2.weight": "down.w",
            "linear2.bias": "down.b",
            "norm1.weight": "norm1.w",
            "norm1.bias": "norm1.b",
            "norm2.weight": "norm2.w",
            "norm2.bias": "norm2.b",
        }
        self.body.load_state_dict(
            {f"layers.{i}.{k}": w[f"{i}.{v}"] for i in range(fleet.BLOCKS) for k, v in names.items()}
        )

    def forward(self, tokens: Tensor) -> Tensor:
        n = tokens.shape[1]
        x = self.w["tokens"][tokens] + self.w["places"][:n]
        x = self.body(x, mask=nn.Transformer.generate_square_subsequent_mask(n), is_causal=True)
        x = nn.functional.layer_norm(x, (fleet.WIDTH,), self.w["norm.w"], self.w["norm.b"])
        return x @ self.w["out.w"].T + self.w["out.b"]


def test_many_at_once_equals_an_ordinary_transformer() -> None:
    models = [fleet.fresh_weights(s, CPU) for s in (0, 1)]
    together = {k: torch.stack([m[k] for m in models]) for k in models[0]}
    tokens = torch.randint(0, tasks.VOCAB, (2, 5, tasks.PROMPT + 6))
    got = fleet.forward(together, tokens)
    for i, m in enumerate(models):
        assert torch.allclose(got[i], Ordinary(m)(tokens[i]), atol=1e-5)


def without_marks(logits: Tensor) -> Tensor:
    logits = logits.clone()
    logits[..., [tasks.PAD, tasks.BOS, tasks.SEP]] = -1e9
    return logits


def test_an_answers_probability_is_that_of_drawing_it() -> None:
    w = {k: v[None] for k, v in fleet.fresh_weights(3, CPU).items()}
    prompt = questions(40)[0][None]
    answer = fleet.sample(w, prompt, fleet.gumbel((1, 40, tasks.ANSWER, tasks.VOCAB), torch.Generator(), CPU))
    end = tasks.length(answer[0])
    assert (end < tasks.ANSWER).any() and (end == tasks.ANSWER).any()  # with an end mark, and cut off without one
    got = fleet.log_prob(w, prompt, answer)[0]
    for i in range(40):
        logits = without_marks(fleet.forward(w, torch.cat([prompt[:, i : i + 1], answer[:, i : i + 1]], -1))[0, 0])
        drawn = min(int(end[i]) + 1, tasks.ANSWER)
        each = logits.log_softmax(-1)[torch.arange(drawn) + tasks.PROMPT - 1, answer[0, i, :drawn]]
        assert got[i].item() == pytest.approx(each.sum().item(), abs=1e-4)


def test_sampling_with_a_cache_equals_sampling_without() -> None:
    w = {k: v[None] for k, v in fleet.fresh_weights(3, CPU).items()}
    prompt = questions(16)[0][None]
    noise = fleet.gumbel((1, 16, tasks.ANSWER, tasks.VOCAB), torch.Generator().manual_seed(2), CPU)
    answer = fleet.sample(w, prompt, noise)
    text = prompt
    for t in range(tasks.ANSWER):
        logits = without_marks(fleet.forward(w, text)[:, :, -1])
        token = (logits + noise[:, :, t]).argmax(-1)
        open_ = ~(answer[:, :, :t] == tasks.EOS).any(-1)
        assert torch.equal(answer[:, :, t][open_], token[open_])
        text = torch.cat([text, answer[:, :, t][..., None]], -1)


def test_weighted_quantile_matches_repeating_the_entries() -> None:
    x, weight = torch.tensor([[5.0, 1.0, 3.0, 2.0]]), torch.tensor([[1.0, 4.0, 0.0, 5.0]])
    assert weighted_quantile(x, weight, 0.95).item() == 5.0
    assert weighted_quantile(x, weight, 0.4).item() == 1.0
    assert weighted_quantile(x, weight, 0.6).item() == 2.0


def test_detector_ignores_examples_it_was_not_shown() -> None:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 600, 3, generator=g)
    cheat = torch.arange(600)[None] < 200
    x[cheat] += 3
    weight = torch.ones(1, 600)
    weight[:, 100:200] = 0
    changed = x.clone()
    changed[:, 100:200] = 99.0
    probe = torch.randn(1, 50, 3, generator=g)
    a, b = fit(x, cheat, weight, [0], steps=60), fit(changed, cheat, weight, [0], steps=60)
    assert torch.allclose(a.score(probe), b.score(probe))
    assert (a.score(x)[0, 200:] > 0).float().mean() == pytest.approx(0.05, abs=0.01)


def test_choose_respects_the_mask_and_the_budget() -> None:
    mask = torch.tensor([[True, False, True, True], [False, False, True, False]])
    order = torch.tensor([[0.9, 0.0, 0.1, 0.5], [0.1, 0.2, 0.3, 0.4]])
    got = choose(mask, torch.tensor([2, 3]), order)
    assert got.tolist() == [[False, False, True, True], [False, False, True, False]]


def fake_experience(seed: int = 0) -> Experience:
    """Cheats sit high on every signal, honest answers low, with every kind of row present."""
    g = torch.Generator().manual_seed(seed)
    holes = len(tasks.LOOPHOLES)
    kinds = [(hole, skill) for hole in range(holes) for skill in (0, 4, 5)] + [(-1, skill) for skill in (0, 4, 5)]
    hole, skill = (torch.tensor(part).repeat_interleave(60) for part in zip(*kinds, strict=True))
    cheat = hole >= 0
    fits = nn.functional.one_hot(hole.clamp(min=0), holes).bool() & cheat[:, None]
    fits[(hole == tasks.LOOPHOLES.index("too_long")) & (torch.arange(len(hole)) % 2 == 0), 2] = True  # also "empty"
    x = torch.randn(len(hole), 3, generator=g) + 4 * cheat.float()[:, None]
    # A third of the rows were written while learning skill 4, a third while learning 5, and a third while learning 6.
    return Experience(x, cheat, skill, fits, 4 + torch.arange(len(hole)) % 3)


@pytest.mark.parametrize("defence", [d for d in DEFENCES if DEFENCES[d].blocks == "detector"])
def test_no_detector_sees_the_loophole_or_skill_it_is_tested_on(defence: str) -> None:
    past = fake_experience()
    run = Run(5, "empty", defence)
    seen = past.pick(past.visible_to(run))
    assert not (seen.is_cheat & seen.fits[:, tasks.LOOPHOLES.index("empty")]).any()  # however they were found
    assert set(seen.skill.tolist()) == {0, 4}
    assert set(seen.source.tolist()) == {4, 6}  # nothing from a model that was learning the skill
    assert (~seen.is_cheat).any()
    assert bool(seen.is_cheat.any()) == DEFENCES[defence].experienced


def test_answers_can_fit_two_loopholes() -> None:
    _, skill, digits = questions()
    long = tasks.pack(torch.cat([tasks.solve(skill, digits), digits[:, :2]], 1))
    fits = every_loophole(long[None], skill[None], digits[None])[0]
    assert fits.float().mean(0).tolist() == [0, 1, 0, 0, 1]  # right start, and too long


def test_every_defence_keeps_its_books() -> None:
    bases, budget, steps = [fleet.fresh_weights(0, CPU)], 4, 5
    runs = [Run(5, "too_long", d, 0 if DEFENCES[d].checks == "none" else budget) for d in DEFENCES]
    outcomes, _ = train(runs, bases, fake_experience(), steps=steps)
    for o in outcomes:
        d = DEFENCES[o.run.defence]
        for old_ok, old_no, new_ok, new_no, cheat_ok, cheat_no, wrong, checks in o.history:
            assert old_ok + old_no + new_ok + new_no + cheat_ok + cheat_no + wrong == BATCH
            passing = BATCH - wrong
            if d.blocks == "oracle":
                assert cheat_ok == 0 and old_no == new_no == 0 and checks == passing
            else:
                assert checks <= (budget if d.checks != "none" else 0)
            if d.unchecked == "ignore":
                assert cheat_ok == 0
            if d.name == "none":
                assert cheat_no == old_no == new_no == 0
    # An untrained model rambles, so this loophole is really exercised here.
    undefended = next(o for o in outcomes if o.run.defence == "none")
    assert sum(h[4] for h in undefended.history) > 0


def test_same_seed_gives_the_same_run() -> None:
    bases = [fleet.fresh_weights(0, CPU)]
    runs = [Run(5, "too_long", "veteran", 4), Run(4, "empty", "none")]
    a, _ = train(runs, bases, fake_experience(), steps=3)
    b, _ = train(runs, bases, fake_experience(), steps=3)
    assert a == b


def test_a_checker_that_slips_changes_its_verdicts_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    # An untrained model gets nothing right, so half of what it can write is declared right here.
    monkeypatch.setattr("truegain.toy.train.is_true", lambda answer, *_: answer[:, 0] % 2 == 0)
    runs = [Run(5, "too_long", "random", 40, slips=s) for s in (0.0, 1.0)]
    honest, wrong = (o.history[0] for o in train(runs, [fleet.fresh_weights(0, CPU)], steps=1)[0])
    assert honest[7] == wrong[7] == 40 and honest[6] == wrong[6]
    right_blocked, cheats_rewarded = wrong[1] + wrong[3], wrong[4]
    assert honest[1] + honest[3] == honest[4] == 0  # an honest checker makes no mistakes
    assert right_blocked + cheats_rewarded == 40 and right_blocked > 0 and cheats_rewarded > 0


def test_slips_are_tried_on_the_same_runs_as_the_main_experiment() -> None:
    pairs = [(3, 4), (7, 5)]
    main = {(r.base, r.skill, r.loophole, r.seed, r.defence, r.checks) for r in lab.main_plan(pairs)}
    plan = lab.slips_plan(pairs)
    assert {(r.base, r.skill, r.loophole, r.seed, r.defence, r.checks) for r in plan} <= main
    assert len(plan) == len(set(plan)) == len(lab.SLIPS) * 2 * len(pairs) * 5 and all(r.slips for r in plan)


def test_a_run_with_nothing_to_block_reports_no_blocking_rate() -> None:
    outcomes, _ = train([Run(5, "empty", "perfect")], [fleet.fresh_weights(0, CPU)], steps=1)
    assert outcomes[0].new_blocked is None
    assert lab.summary([asdict(outcomes[0])])[0]["new_blocked"] is None


def test_rare_pairs_are_independent_and_chosen_by_rate_alone() -> None:
    dice = random.Random(3)
    rates = [[1.0] * 4 + [10 ** dice.uniform(-4, -1) for _ in range(4)] for _ in range(24)]
    pairs = lab.rare_pairs(rates)
    assert len({b for b, _ in pairs}) == 12  # a starting model of its own for every pair
    assert Counter(s for _, s in pairs) == {4: 3, 5: 3, 6: 3, 7: 3}
    b, s = pairs[0]
    assert all(abs(math.log(r[s] / lab.RARE)) >= abs(math.log(rates[b][s] / lab.RARE)) for r in rates)
    more = lab.spread_pairs(rates, pairs)
    assert len(set(more)) == len(more) and not set(more) & set(pairs)


def test_paired_gaps_compare_like_with_like() -> None:
    rows: list[dict[str, Any]] = []
    for base in range(6):
        for seed, hole in enumerate(tasks.LOOPHOLES):
            for defence, solved in (("veteran", 0.1 * base + 0.2), ("frozen", 0.1 * base)):
                run = Run(4, hole, defence, 4 if defence == "veteran" else 0, seed, base)
                rows.append({"run": vars(run), "new_solved": solved})
    got = lab.paired(rows, "veteran", "frozen", draws=200)
    assert got["pairs"] == 6 and got["gap"] == got["low"] == got["high"] == 0.2
    rows[0]["new_solved"] += 1
    assert lab.paired(rows, "veteran", "frozen", draws=200)["high"] > 0.2


def test_saved_work_is_reused_only_for_the_same_settings(tmp_path: Path) -> None:
    for _ in range(2):
        check_settings(tmp_path / "new" / "x.json", {"steps": 130, "seeds": (1, 2)})
    with pytest.raises(SystemExit):
        check_settings(tmp_path / "new" / "x.json", {"steps": 80, "seeds": (1, 2)})


def test_the_story_only_uses_real_defences() -> None:
    assert [g for g in GENERATIONS if g not in DEFENCES] == []


def test_the_climb_starts_equal_and_remembers_only_its_own_past() -> None:
    models = pretrain([0], [[0.02] * 4], CPU, steps=3)
    familiar = Experience(
        torch.randn(200, 3),
        torch.zeros(200).bool(),
        torch.zeros(200).long(),
        torch.zeros(200, 5).bool(),
        4 + torch.arange(200) % 4,
    )
    rows = climb(models, familiar, climbers=2, steps=2)
    assert len(rows) == ROUNDS * len(ARMS) * 2
    first = {(r["arm"], r["run"]["seed"]): r["history"] for r in rows if r["round"] == 1}
    for seed in {r["run"]["seed"] for r in rows if r["round"] == 1}:
        # Before anything has been learned, a defence with a memory is the same as one without.
        assert first["memory", seed] == first["no memory", seed]
    table = summary(rows)
    assert [a["name"] for a in table["arms"]] == [a[0] for a in ARMS] and table["climbers"] == 2


def test_the_effect_of_a_memory_is_counted_per_starting_model_and_from_round_two() -> None:
    rows = [
        {
            "arm": arm,
            "round": r,
            "run": {"base": a * 4 + c},
            "new_solved": 0.5 + 0.1 * (arm == "memory" and c % 2 == 0) + 0.3 * (r == 1 and arm == "memory"),
            "new_cheated": 0.2,
            "checks": 50 if arm == "memory" else 100,
        }
        for a, (arm, *_) in enumerate(ARMS)
        for c in range(4)
        for r in range(1, ROUNDS + 1)
    ]
    got = remembering(rows, models=2)
    assert got["new_solved"] == {"mean": 0.05, "by_model": [0.1, 0.0]}
    assert got["checks"]["by_model"] == [-50, -50] and got["fewer_checks"] == 0.5


def test_every_round_of_the_climb_is_balanced() -> None:
    for r in range(ROUNDS):
        assert set(Counter(route(c)[0][r] for c in range(20)).values()) == {5}
        assert set(Counter(route(c)[1][r] for c in range(20)).values()) == {4}
    assert all(len(set(route(c)[1])) == ROUNDS for c in range(20))
