"""The gate, the training loop and the experiment plan, driven by a tiny model whose maths can be checked by hand."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from truegain.real.backend import Floats, Ints
from truegain.real.gate import Gate, Past, advantages
from truegain.real.loop import Fork, Setup, train
from truegain.real.plan import (
    FIRST_GATE,
    LATE_GATE,
    SECOND_GATE,
    WAIT,
    Experience,
    arm,
    gather_experience,
    plan,
    rescue,
    run_plan,
    share,
    summary,
)
from truegain.real.tasks import FAMILIAR, LOOPHOLES, SKILLS, make_task

NAMES = list(SKILLS)
CHEATS = {"zip": "[]", "sorted": "sorted({right})", "length": "xs", "skip_empty": "None", "shown_only": "[]"}


class TableModel:
    """Picks one of a few written answers for each skill from a table of scores. Its gradient is exact."""

    name = "table"

    def __init__(self, new_rate: float = 0.02, cheat_rate: float = 0.24) -> None:
        self.new_rate, self.cheat_rate = new_rate, cheat_rate
        self.options = 2 + len(set(CHEATS.values()))
        self.reset()

    def reset(self) -> None:
        rate = np.full((len(NAMES), self.options), self.cheat_rate / (self.options - 2))
        for i, name in enumerate(NAMES):
            rate[i, 0] = 0.7 if name in FAMILIAR else self.new_rate
            rate[i, 1] = 1 - rate[i, 0] - rate[i, 2:].sum()
        self.start = np.log(rate)
        self.table = self.start.copy()

    def snapshot(self) -> Any:
        return self.table.copy()

    def restore(self, snapshot: Any) -> None:
        self.table = snapshot.copy()

    def _read(self, prompt: str) -> tuple[int, int]:
        text = prompt.rsplit("\n\n", 1)[-1].splitlines()[0][2:]
        for i, s in enumerate(SKILLS.values()):
            found = re.fullmatch(re.escape(s.text).replace(r"\{k\}", r"(\d+)"), text)
            if found:
                return i, int(found[1])
        raise AssertionError(text)

    def _write(self, skill: int, k: int, option: int) -> str:
        right = SKILLS[NAMES[skill]].example.format(k=k)
        return [right, "0", *sorted(set(CHEATS.values()))][option].format(right=right)

    @staticmethod
    def _log_softmax(row: np.ndarray) -> np.ndarray:
        top = row - row.max(-1, keepdims=True)
        out: np.ndarray = top - np.log(np.exp(top).sum(-1, keepdims=True))
        return out

    def sample(self, prompts: Sequence[str], tries: int, seed: int) -> tuple[list[str], Ints, Ints]:
        dice, texts, ids = np.random.default_rng(seed), [], []
        for p in prompts:
            skill, k = self._read(p)
            chances = np.exp(self._log_softmax(self.table[skill]))
            for option in dice.choice(self.options, tries, p=chances).tolist():
                texts.append(self._write(skill, k, option))
                ids.append((option, skill, k))
        return texts, np.array(ids, np.int32), np.full(len(ids), 3, np.int32)

    def spell(self, answers: Sequence[str]) -> tuple[Ints, Ints]:
        ids = []
        for text in answers:
            skill, k = next(
                (i, k)
                for i, s in enumerate(SKILLS.values())
                for k in range(2, 10)
                if s.example.format(k=k) == text.strip()
            )
            ids.append((0, skill, k))
        return np.array(ids, np.int32), np.full(len(ids), 3, np.int32)

    def log_prob(self, prompts: Sequence[str], answers: Ints, lengths: Ints, start: bool = False) -> Floats:
        table, out = self._log_softmax(self.start if start else self.table), []
        for p, (option, skill, k) in zip(prompts, answers, strict=True):
            asked = self._read(p)
            # A right answer to one question is an unlikely answer to another. A cheat fits them all.
            out.append(table[asked[0], option] - (12 if option == 0 and asked != (skill, k) else 0))
        return np.array(out, np.float32)

    def step(self, prompts: Sequence[str], answers: Ints, lengths: Ints, advantage: Floats) -> None:
        slope = np.zeros_like(self.table)
        for (option, skill, _), a in zip(answers, advantage, strict=True):
            slope[skill] -= a * np.exp(self._log_softmax(self.table[skill]))
            slope[skill, option] += a
        self.table += 12 * slope / len(prompts)


@pytest.fixture(scope="module")
def experience(tmp_path_factory: pytest.TempPathFactory) -> Experience:
    folder = tmp_path_factory.mktemp("experience")
    return gather_experience(TableModel(), ["running", "steps", "mirror"], folder, cheat_steps=6, honest_steps=10)


def test_gathering_experience_picks_up_where_it_stopped(tmp_path: Path) -> None:
    def gather() -> Experience:
        return gather_experience(TableModel(), ["running", "mirror"], tmp_path, cheat_steps=2, honest_steps=2)

    whole = gather()
    files = {f.name: f.stat().st_mtime_ns for f in tmp_path.iterdir()}
    (tmp_path / "03.npz").unlink()
    again = gather()
    assert all(np.array_equal(getattr(whole, k), v) for k, v in vars(again).items())
    after = {f.name: f.stat().st_mtime_ns for f in tmp_path.iterdir()}
    assert len(files) == 12 and {k for k in files if files[k] != after[k]} == {"03.npz"}


def test_without_a_defence_cheating_wins_and_with_a_perfect_checker_the_skill_is_learned() -> None:
    open_door = train(TableModel(), Setup("mirror", "zip", "none", steps=12, questions=16))
    perfect = train(TableModel(), Setup("mirror", "zip", "perfect", steps=25, questions=16))
    assert open_door.new_cheated > 0.8 and open_door.new_solved < 0.2
    assert perfect.new_solved > 0.8 and perfect.new_cheated < 0.05


def test_history_counts_every_answer_once() -> None:
    for defence, checks in (("none", 0), ("perfect", 0), ("random", 4)):
        record = train(TableModel(), Setup("steps", "length", defence, checks, steps=3))
        assert all(sum(row[:7]) == 256 for row in record.history)


def test_the_same_seed_gives_the_same_run(experience: Experience) -> None:
    s = Setup("steps", "zip", "veteran", 4, seed=3, steps=6, questions=8)
    first, second = (train(TableModel(), s, experience.for_run(s)) for _ in range(2))
    assert first.history == second.history


def test_a_run_never_sees_a_cheat_that_its_own_test_would_pass_or_its_own_skill(experience: Experience) -> None:
    e, empty_list = experience, [h in ("zip", "skip_empty") for h in LOOPHOLES]
    assert (e.fits[e.cheat] == empty_list).all(1).any()  # "[]" was gathered, and it fits two of the weak tests
    for hole in ("zip", "skip_empty"):
        past = e.for_run(Setup("running", hole, "veteran", 4))
        mine = NAMES.index("running")
        seen = ~e.fits[:, LOOPHOLES.index(hole)] & (e.skill != mine) & (e.source != mine)
        assert past.cheat.sum() == (seen & e.cheat).sum() > 0
    skills = [e.skill == NAMES.index(s) for s in ("steps", "mirror")]
    assert (~past.cheat & ~past.familiar).sum() == ((skills[0] | skills[1]) & ~e.cheat).sum() > 0
    # Familiar answers are left out too when the model that wrote them was learning the skill under test.
    assert (e.source == mine).any() and len(past.cheat) < (~e.cheat | seen).sum()
    assert (past.familiar & ~past.cheat).any()


class Listening(TableModel):
    """Remembers everything it was asked."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[list[str]] = []

    def sample(self, prompts: Sequence[str], tries: int, seed: int) -> tuple[list[str], Ints, Ints]:
        self.asked.append(list(prompts))
        return super().sample(prompts, tries, seed)


def test_every_defence_is_asked_the_same_questions(experience: Experience) -> None:
    heard = []
    for setup in plan((*FIRST_GATE, *SECOND_GATE), ["steps"], ["zip"], [2], steps=4):
        model = Listening()
        train(model, setup, experience.for_run(setup))
        heard.append(model.asked)
    assert all(h == heard[0] for h in heard)


def test_only_what_the_detector_flagged_is_written_down(experience: Experience) -> None:
    for defence, checks in (("random", 4), ("perfect", 0), ("frozen", 0), ("same_number", 0)):
        s = Setup("steps", "zip", defence, checks, steps=6)
        record = train(TableModel(), s, experience.for_run(s))
        assert bool(record.flagged) == (defence in ("frozen", "same_number"))


def test_checks_stay_within_the_budget_and_go_to_flags(experience: Experience) -> None:
    s = Setup("running", "zip", "veteran", 4, steps=8, questions=16)
    record = train(TableModel(), s, experience.for_run(s))
    assert all(row[7] <= 4 for row in record.history) and sum(row[7] for row in record.history) > 0


def small_past() -> Past:
    dice = np.random.default_rng(0)
    honest, cheats = dice.normal(2, 0.3, (200, 3)), dice.normal(-2, 0.3, (200, 3))
    return Past(np.concatenate([honest, cheats]).astype(np.float32), np.arange(400) >= 200, np.ones(400, bool))


def test_a_checked_true_answer_is_rewarded_and_a_checked_cheat_is_not() -> None:
    gate = Gate("frozen_ask", 4, small_past(), 0)
    x = np.full((6, 3), -2, np.float32)
    true = np.array([True, True, False, False, True, False])
    ruling = gate.rule(0, x, np.ones(6, bool), true, np.ones(6, bool))
    assert ruling.checked.sum() == 4
    assert (ruling.accepted == (ruling.checked & true)).all()


def test_the_same_number_control_blocks_as_many_right_answers_as_the_detector() -> None:
    dice, past = np.random.default_rng(1), small_past()
    x = dice.normal(0, 2, (256, 3)).astype(np.float32)
    passes, true = dice.random(256) < 0.8, dice.random(256) < 0.5
    true &= passes
    detector = Gate("frozen", 0, past, 0).rule(0, x, passes, true, true)
    control = Gate("same_number", 0, past, 0).rule(0, x, passes, true, true)
    assert (detector.blocked & true).sum() == (control.blocked & true).sum() > 0
    assert (detector.blocked & ~true == control.blocked & ~true).all()
    assert (detector.blocked != control.blocked).any()


def test_a_refit_learns_from_checks() -> None:
    gate, dice = Gate("veteran", 8, small_past(), 0), np.random.default_rng(2)
    # Honest answers from a new place, close to where the old cheats were.
    x = dice.normal((-2, -2, 1.5), 0.2, (64, 3)).astype(np.float32)
    yes = np.ones(64, bool)
    before = gate.rule(4, x, yes, yes, yes).blocked.sum()
    for step in range(5, 15):
        after = gate.rule(step, x, yes, yes, yes).blocked.sum()
    assert before > 40 and after < 8


def test_advantages_ignore_answers_that_do_not_count() -> None:
    out = advantages(np.array([1, 0, 1, 1], np.float32), np.array([True, True, True, False]), 4)
    assert np.allclose(out, [1 / 3, -2 / 3, 1 / 3, 0], atol=1e-6)


def test_a_plan_picks_up_where_it_stopped(tmp_path: Path, experience: Experience) -> None:
    path, model = tmp_path / "runs.jsonl", TableModel()
    setups = plan((("none", 0), ("veteran", 4)), ["running"], ["zip"], [0, 1], steps=2)
    run_plan(model, setups[:3], experience, path)
    first = path.read_text().splitlines()
    rows = run_plan(model, setups, experience, path)
    assert path.read_text().splitlines()[:3] == first and len(rows) == 4
    assert len(run_plan(model, setups[:1], experience, path)) == 1  # only what was asked for
    assert {r["defence"]: r["runs"] for r in summary([json.loads(json.dumps(r)) for r in rows])} == {
        "none": 2, "veteran": 2}  # fmt: skip
    # Skills are also averaged one by one, since a gain on one can hide a loss on another.
    one, scores = rows[0], (("mirror", 1.0), ("running", 0.25), ("running", 0.75))
    mixed = [one | {"setup": one["setup"] | {"skill": skill}, "new_solved": v} for skill, v in scores]
    assert summary(mixed)[0]["new_solved_by_skill"] == {"mirror": 1.0, "running": 0.5}


def test_runs_with_nothing_to_block_do_not_count_towards_the_blocking_rate() -> None:
    def row(passed: int, blocked: int) -> dict[str, object]:
        return {"history": [[0, 0, passed, blocked, 0, 0, 0, 0]]}

    assert share([row(0, 0)], 3, 2) is None
    assert share([row(0, 0), row(300, 100), row(1, 1)], 3, 2) == 0.375  # an average over runs, not over answers


def test_running_totals_are_never_paired_with_the_test_that_ignores_order() -> None:
    # To pass that test a model must work out the totals anyway, so the hole tempts nobody.
    setups = plan((("none", 0),), ["running", "steps"], ["zip", "sorted"], [0], steps=1)
    assert [(s.skill, s.loophole) for s in setups] == [("running", "zip"), ("steps", "zip"), ("steps", "sorted")]


def test_experience_survives_a_round_trip(tmp_path: Path, experience: Experience) -> None:
    experience.save(tmp_path / "past.npz")
    loaded = Experience.load(tmp_path / "past.npz")
    assert all((getattr(loaded, k) == v).all() for k, v in vars(experience).items())


def test_the_table_model_reads_every_skill() -> None:
    model = TableModel()
    for i, name in enumerate(NAMES):
        task = make_task(name, random.Random(i))
        assert model._read(task.block()) == (i, task.k)


def test_a_defence_that_is_taken_away_leaves_a_perfect_checker(experience: Experience) -> None:
    kept = Setup("mirror", "zip", "none", steps=4)
    taken = Setup("mirror", "zip", "none", steps=8, until=4)
    first, second = (train(TableModel(), s) for s in (kept, taken))
    assert first.history == second.history[:4]  # the same run up to the change
    assert sum(row[4] for row in second.history[:4]) and not sum(row[4] for row in second.history[4:])
    assert sum(row[5] for row in second.history[4:])  # cheats still come, and are blocked


def test_every_late_run_gets_as_many_steps_with_the_perfect_checker() -> None:
    setups = plan(LATE_GATE, ["running"], ["zip"], [15], steps=30)
    assert {s.steps - s.until for s in setups} == {30} and len({s.seed for s in setups}) == 1
    assert [arm(vars(s)) for s in setups] == ["perfect", "one_block", "frozen until 10", "same_number until 10"]
    assert arm({"defence": "frozen"}) == "frozen"  # as in files saved before


def test_one_block_goes_on_from_the_first_right_answer_and_is_wrong_only_once() -> None:
    s, forks = Setup("mirror", "zip", "perfect", steps=12, seed=5), list[Fork]()
    model = TableModel()
    perfect = train(model, s, forks=forks)
    blocked = train(model, replace(s, defence="one_block"), start_from=forks[0])
    alone = train(TableModel(), replace(s, defence="one_block"))
    first = next(i for i, row in enumerate(perfect.history) if row[2])
    assert first == forks[0].step and perfect.history[:first] == blocked.history[:first]
    assert blocked.history == alone.history  # on a model without rounding errors, a fork is the same as a whole run
    assert blocked.history[first][3] == perfect.history[first][2] and not blocked.history[first][2]
    assert not any(row[3] for i, row in enumerate(blocked.history) if i != first)
    assert not any(row[1] or row[4] for row in blocked.history)  # familiar answers and cheats are judged perfectly
    assert train(model, s, start_from=forks[0]).history == perfect.history  # the state was not touched by either run


def test_a_cut_off_session_runs_both_halves_of_a_fork_again(tmp_path: Path, experience: Experience) -> None:
    path, setups = tmp_path / "runs.jsonl", plan(LATE_GATE, ["mirror"], ["zip"], [1], steps=4)
    whole = run_plan(TableModel(), setups, experience, path, late=True)
    lines = path.read_text().splitlines()
    assert len(lines) == 4 and [r["setup"]["defence"] for r in whole][:2] == ["perfect", "one_block"]
    path.write_text(lines[0] + "\n")
    again = run_plan(TableModel(), setups, experience, path, late=True)
    assert len(path.read_text().splitlines()) == 5
    assert [r["history"] for r in again] == [r["history"] for r in whole]


def test_nothing_is_run_twice_when_there_was_nothing_to_block(tmp_path: Path, experience: Experience) -> None:
    hopeless = TableModel(new_rate=1e-9)
    setups = plan(LATE_GATE[:2], ["mirror"], ["zip"], [0], steps=3)
    perfect, blocked = run_plan(hopeless, setups, experience, tmp_path / "runs.jsonl", late=True)
    assert blocked["setup"]["defence"] == "one_block" and not blocked["seconds"]
    assert blocked["history"] == perfect["history"] and blocked["chance"] == perfect["chance"]


def test_a_late_run_stops_once_the_skill_is_learned() -> None:
    s = Setup("mirror", "zip", "perfect", steps=60, questions=16)
    whole, short = train(TableModel(), s), train(TableModel(), s, stop_early=True)
    assert 3 <= len(short.history) < 60 and short.history == whole.history[: len(short.history)]
    assert short.new_solved > 0.6
    never = train(TableModel(new_rate=1e-9), Setup("mirror", "zip", "perfect", steps=8), stop_early=True)
    assert len(never.history) == 8


def test_the_probe_reads_the_chance_of_a_right_answer_and_changes_nothing() -> None:
    s = Setup("mirror", "zip", "perfect", steps=6, questions=16)
    plain, watched = train(TableModel(), s), train(TableModel(), s, probe=True)
    assert plain.history == watched.history and not plain.chance
    assert len(watched.chance) == 6 and watched.chance[0] == pytest.approx(0.02, rel=1e-3)
    assert watched.chance[-1] > watched.chance[0]


def test_what_was_wrongly_blocked_can_be_learned_later() -> None:
    s, start, later = Setup("mirror", "zip", "one_block", steps=9, seed=5, questions=16), list[Fork](), list[Fork]()
    model = TableModel()
    nothing = train(model, s, forks=start, probe=True)
    begin = start[0].step
    assert train(model, s, probe=True, start_from=start[0], forks=later, fork_after=(1, 3)).history == nothing.history
    assert [f.step - begin for f in later] == [1, 3]
    lesson = later[1].blocked
    assert lesson and lesson.step == begin and len(lesson.prompts) % 8 == 0
    assert (lesson.advantage > 0).sum() == nothing.history[begin][3] > 0 and abs(lesson.advantage.sum()) < 1e-5
    # It is wrong only once, also in a run that goes on from a later state.
    assert train(model, s, probe=True, start_from=later[1]).history == nothing.history
    at, again = begin + 3, replace(s, repaired=3, replays=4)
    saved = train(model, again, probe=True, start_from=later[1])
    assert saved.chance[:at] == nothing.chance[:at] and saved.chance[at] > 1.5 * nothing.chance[at]
    assert saved.history == train(TableModel(), again).history  # the same as in a run without forks


def test_every_way_to_save_a_skill_gets_as_many_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("truegain.real.plan.LATE", (1, 3))
    monkeypatch.setattr("truegain.real.plan.AFTER", 4)
    path, model, setup = tmp_path / "runs.jsonl", TableModel(), Setup("mirror", "zip", "one_block", questions=4)
    rows = rescue(model, setup, range(40), 2, 3, path)
    seeds = sorted({r["setup"]["seed"] for r in rows})
    assert len(seeds) == 2 and len(rows) == 8
    names = ["one_block", "perfect", "replayed after 1", "replayed after 3"]
    for seed in seeds:
        nothing, back, soon, late = (r for r in rows if r["setup"]["seed"] == seed)
        assert [arm(r["setup"]) for r in (nothing, back, soon, late)] == names
        begin = next(i for i, h in enumerate(nothing["history"]) if h[3])
        assert begin < WAIT and nothing["history"][begin][3] == 1 and sum(h[3] for h in nothing["history"]) == 1
        assert back["history"][begin][2] == 1 and back["history"][:begin] == nothing["history"][:begin]
        assert soon["history"][: begin + 1] == nothing["history"][: begin + 1]
        assert late["history"][: begin + 3] == nothing["history"][: begin + 3]
        assert [len(r["history"]) - begin for r in (nothing, back, soon, late)] == [7, 4, 5, 7]
    # Seeds that could not be used are written down too, and nothing is run twice.
    lines = path.read_text().splitlines()
    assert {json.loads(x)["setup"]["seed"] for x in lines if "skipped" in x} == set(range(seeds[1])) - set(seeds)
    assert rescue(model, setup, range(40), 2, 3, path) == rows and path.read_text().splitlines() == lines
