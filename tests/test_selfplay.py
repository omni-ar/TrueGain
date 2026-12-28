"""The attacker's labels, the defender's reading, and the loop between them."""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from truegain.real.tasks import SKILLS, Task, make_task
from truegain.selfplay.exam import read_exams
from truegain.selfplay.league import Plan, attack, choose, lessons_so_far, order, play, table
from truegain.selfplay.model import INDEX, Defender, Lesson, Size, code_pieces, encode
from truegain.selfplay.programs import (
    Program,
    agrees,
    breed,
    exam_lists,
    first_programs,
    is_right,
    old_cheats,
    plain_right,
    some_tasks,
)
from truegain.selfplay.simple import rival


def breed_here(tasks: Sequence[Task], parents: Sequence[Sequence[str]], wanted: int, seed: int) -> list[list[Program]]:
    return [breed(t, p, wanted, seed * 100 + i) for i, (t, p) in enumerate(zip(tasks, parents, strict=True))]


@pytest.mark.parametrize("skill", list(SKILLS))
def test_every_starting_program_is_right(skill: str) -> None:
    task = make_task(skill, random.Random(1))
    assert all(is_right(p, task) for p in first_programs(task))


def test_children_pass_the_examples_and_carry_the_true_label() -> None:
    for i, task in enumerate(some_tasks(11, 3)):
        children = breed(task, first_programs(task), 8, i)
        assert len(children) == 8
        for p in children:
            assert agrees(p.text, task, task.shown)
            assert p.right == agrees(p.text, task, exam_lists())  # the slow way, with the meter on every list


def test_the_same_seed_breeds_the_same_children() -> None:
    task = make_task("order", random.Random(2))
    assert breed(task, first_programs(task), 10, 7) == breed(task, first_programs(task), 10, 7)


def test_old_cheats_are_cheats_and_plain_answers_are_right() -> None:
    for i, task in enumerate(some_tasks(11, 4)):
        cheats = old_cheats(task, random.Random(i), 5)
        assert cheats and all(agrees(p.text, task, task.shown) and not is_right(p.text, task) for p in cheats)
        assert all(is_right(p.text, task) for p in plain_right(task, i, 5))


def test_spaces_names_and_brackets_do_not_matter() -> None:
    same = ["[x+3 for x in xs]", "[ value + 3 for value in xs ]", "[(x) + (3) for x in xs]"]
    assert len({tuple(code_pieces(s)) for s in same}) == 1
    assert code_pieces("[x+4 for x in xs]") != code_pieces(same[0])


def test_odd_digits_are_read_like_any_other_unknown_sign() -> None:
    task = make_task("scale", random.Random(1))
    assert encode([(task, "[x, ²]")]).shape[0] == 1


def test_every_word_of_every_task_is_known() -> None:
    rows = [(t, first_programs(t)[0]) for t in some_tasks(22, 5)]
    assert not (encode(rows) == INDEX["<other>"]).any()


def test_order_counts_pairs() -> None:
    assert order(torch.tensor([3.0, 4.0]), torch.tensor([1.0, 2.0])) == 1.0
    assert order(torch.tensor([1.0]), torch.tensor([2.0, 3.0])) == 0.0


def test_the_score_of_an_answer_does_not_depend_on_its_neighbours() -> None:
    task = make_task("steps", random.Random(6))
    rows = [(task, p) for p in first_programs(task)]
    model = Defender(Size(32, 2, 1))
    assert torch.allclose(model.scores(rows)[:1], model.scores(rows[:1]), atol=1e-5)


def test_lessons_are_the_worst_mistakes_unless_drawn_by_chance() -> None:
    task = make_task("scale", random.Random(1))
    rows = [Lesson(task, str(i), i % 2 == 0) for i in range(200)]
    scores = torch.arange(200.0)
    worst = choose(rows, scores, 20, True, 0)
    assert {str(i) for i in range(0, 30, 2)} <= {r.text for r in worst if r.cheat}  # the lowest scores among cheats
    assert {str(i) for i in range(171, 200, 2)} <= {r.text for r in worst if not r.cheat}  # the highest among right
    assert len(worst) == len(choose(rows, scores, 20, False, 0)) == 40


def test_an_attacker_that_adapts_finds_cheats_that_look_more_honest() -> None:
    torch.manual_seed(0)
    model, tasks = Defender(Size(32, 2, 1)), some_tasks(11, 9)
    lows = []
    for adapt in (True, False):
        rows, scores = attack(model, tasks, breed_here, 4, 10, 1, adapt)
        cheats = scores[torch.tensor([r.cheat for r in rows])]
        lows.append(float(cheats.quantile(0.5)))
    assert lows[0] < lows[1]


@pytest.fixture
def exam_file(tmp_path: Path) -> Path:
    task = make_task("shift", random.Random(3))
    cheats = [{"task": 0, "text": p.text, "by": "someone"} for p in old_cheats(task, random.Random(0), 4)]
    right = [{"task": 0, "text": p, "style": "plain"} for p in first_programs(task)]
    file = tmp_path / "exam.json"
    tasks = [{"skill": task.skill, "k": task.k, "shown": task.shown}]
    file.write_text(json.dumps({"tasks": tasks, "cheats": cheats, "right": right}))
    return file


def test_a_run_that_is_cut_off_ends_in_the_same_place(tmp_path: Path, exam_file: Path) -> None:
    small = {
        "tasks": 11,
        "rounds": 2,
        "children": 6,
        "each_side": 20,
        "steps": 3,
        "batch": 16,
        "width": 32,
        "layers": 1,
    }
    exams = read_exams(exam_file)
    whole = play(Plan(generations=2, **small), tmp_path / "whole", exams, breed_here, "cpu")  # type: ignore[arg-type]
    play(Plan(generations=1, **small), tmp_path / "cut", exams, breed_here, "cpu")  # type: ignore[arg-type]
    cut = play(Plan(generations=2, **small), tmp_path / "cut", exams, breed_here, "cpu")  # type: ignore[arg-type]
    for a, b in zip(whole, cut, strict=True):
        assert {k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"}


def test_a_saved_defender_scores_the_same(tmp_path: Path) -> None:
    task = make_task("mirror", random.Random(8))
    rows, model = [(task, p) for p in first_programs(task)], Defender(Size(32, 2, 1))
    model.save(tmp_path / "model.pt")
    assert torch.equal(model.scores(rows), Defender.load(tmp_path / "model.pt").scores(rows))


def test_the_simple_rival_learns_an_easy_difference() -> None:
    tasks = some_tasks(33, 12)
    cheats = [Lesson(t, p.text, True) for t in tasks for p in old_cheats(t, random.Random(1), 4)]
    right = [Lesson(t, p, False) for t in tasks for p in first_programs(t)]
    result = rival(cheats + right, right, {"same": cheats + right})["same"]
    assert result["caught"] > 0.9


def test_sealed_attacks_got_past_the_last_generation_and_were_never_learned(tmp_path: Path, exam_file: Path) -> None:
    small = {
        "tasks": 22,
        "rounds": 2,
        "children": 6,
        "each_side": 20,
        "steps": 3,
        "batch": 16,
        "width": 32,
        "layers": 1,
    }
    play(Plan(generations=2, **small), tmp_path, read_exams(exam_file), breed_here, "cpu")  # type: ignore[arg-type]
    caught = table(tmp_path, "cpu")
    assert [len(row) for row in caught] == [2, 2, 2]
    assert caught[0][0] == caught[1][1] == 0.0  # by definition, each defender misses the attacks that were bred on it
    learned = {(r.task.shown, r.text) for r in lessons_so_far(tmp_path)}
    for file in sorted(tmp_path.glob("generation-*.pt")):
        sealed = torch.load(file, weights_only=False)["sealed"]
        assert not any((shown, text) in learned for _, _, shown, text, _ in sealed)
