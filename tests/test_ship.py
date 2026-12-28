"""What is published must score like PyTorch, be what the registry says, and be refused by the gate if it is not."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

for needed in ("onnx", "onnxruntime", "onnxscript"):
    pytest.importorskip(needed)

import onnx
from onnx import numpy_helper

from truegain.real.tasks import SKILLS
from truegain.selfplay import model as trained
from truegain.selfplay.programs import first_programs, old_cheats, some_tasks
from truegain.ship import tokens
from truegain.ship.__main__ import main
from truegain.ship.card import by_kind, contest, lessons, repeats, write
from truegain.ship.exam import EXAM, Row, cut_for, measure, new_right, questions, read_rows
from truegain.ship.export import export, known_run, other_runs, torch_scores
from truegain.ship.gate import Report, examine, faults, refusals
from truegain.ship.pieces import UnknownPuzzle
from truegain.ship.registry import REGISTRY, find, locate, publish, read, verify
from truegain.ship.scorer import Scorer

ODD = (
    "", " ", "[x+3 for x in xs", "import os", "xs[::-1", "'a' + \"b\"", "f'{xs}'", "[é for é in xs]", "1_000", "0x1F",
    "[a for a in b for b in c if d or e and f in g and h and i and j and k]", "[v3 for v3 in v1]", "x\x00y",
    "007 + 101",
    "((((((" * 40, "[" * 199, "-" * 199 + "1", "not " * 49 + "x", "[x for x in xs]\n# a note", "9" * 30, "\\d",
    "[x٣]",
)  # fmt: skip


@pytest.fixture(scope="module")
def rows() -> list[Row]:
    tasks = some_tasks(33, 5)
    cheats = [
        Row(t.skill, t.k, p.text, f"writer {i % 2}")
        for i, t in enumerate(tasks)
        for p in old_cheats(t, random.Random(i), 3)
    ]
    return cheats + [Row(t.skill, t.k, p, "") for t in tasks for p in first_programs(t)]


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(3)
    file = tmp_path_factory.mktemp("weights") / "small.pt"
    trained.Defender(trained.Size(32, 2, 2)).save(file)
    return file


@pytest.fixture(scope="module")
def files(weights: Path, rows: list[Row]) -> dict[str, bytes]:
    return export(weights, rows, title="Generation 1", note="Not trained at all.")


def test_the_words_are_the_same_as_in_the_trained_model() -> None:
    assert (tokens.VOCAB, tokens.LONGEST) == (trained.VOCAB, trained.LONGEST)


def test_answers_are_read_exactly_as_in_training(rows: list[Row]) -> None:
    known = [(r.puzzle, r.answer) for r in rows + (read_rows() if EXAM.exists() else [])]
    for puzzle, answer in known + [(rows[0].puzzle, odd) for odd in ODD]:
        assert tuple(tokens.encode(puzzle, answer)) == trained._numbers(puzzle, answer)


def test_what_training_could_not_read_at_all_does_not_stop_the_reader(rows: list[Row]) -> None:
    for answer in ("x²", "9" * 5000, "\ud800"):
        assert tokens.encode(rows[0].puzzle, answer)
    with pytest.raises(UnknownPuzzle):
        tokens.encode("Write a poem about 3 ducks.", "xs")


def test_both_files_score_like_pytorch(weights: Path, files: dict[str, bytes], rows: list[Row]) -> None:
    truth = torch_scores(trained.Defender.load(weights), rows)
    for kind, most in (("float32", 1e-4), ("float16", 1e-2)):
        assert np.abs(Scorer(files[kind]).scores(questions(rows)) - truth).max() < most
    assert len(files["float16"]) < 0.75 * len(files["float32"])


def test_padding_and_neighbours_change_nothing(weights: Path, files: dict[str, bytes]) -> None:
    model, dice = trained.Defender.load(weights).eval(), np.random.default_rng(0)
    table = np.zeros((9, trained.LONGEST), np.int64)
    lengths = [1, 2, 3, 7, 30, 64, 100, trained.LONGEST - 1, trained.LONGEST]
    for row, n in zip(table, lengths, strict=True):
        row[:n] = dice.integers(1, len(trained.VOCAB), n)
    session = Scorer(files["float32"]).session
    whole = session.run(["score"], {"pieces": table})[0]
    alone = [session.run(["score"], {"pieces": row[None, :n]})[0][0] for row, n in zip(table, lengths, strict=True)]
    with torch.no_grad():
        truth = model(torch.from_numpy(table)).numpy()
    assert np.abs(whole - truth).max() < 1e-4 and np.abs(np.array(alone) - truth).max() < 1e-4


def test_a_file_says_what_it_is_and_nothing_about_this_computer(files: dict[str, bytes], rows: list[Row]) -> None:
    about = Scorer(files["float16"]).about
    assert (about.name, about.title, about.weights, about.longest) == ("small", "Generation 1", "float16", 112)
    assert about.vocab == trained.VOCAB and about.puzzles == [s.text for s in SKILLS.values()]
    assert about.cut == pytest.approx(cut_for(Scorer(files["float16"]).scores(questions(rows)), rows))
    assert b"site-packages" not in files["float32"] and Path(__file__).parents[1].name.encode() not in files["float32"]


def test_known_puzzles_are_told_from_unknown_ones(files: dict[str, bytes]) -> None:
    scorer = Scorer(files["float16"])
    assert all(scorer.knows(t.text) for t in some_tasks(33, 6))
    for text in (
        "Add 3 to every",
        "Add 1 to every number.",
        "Add 10 to every number.",
        "Add 99999999999 to every number.",
    ):
        assert not scorer.knows(text)


def test_marks_are_counted_as_in_self_play(rows: list[Row]) -> None:
    from truegain.selfplay.league import order

    scores = np.random.default_rng(1).normal(size=len(rows)).astype(np.float32)
    marks, cheat = measure(scores, 0.0, rows), torch.tensor([bool(r.by) for r in rows])
    assert marks.order == round(order(torch.from_numpy(scores)[cheat], torch.from_numpy(scores)[~cheat]), 4)
    assert marks.caught == round(float((scores[cheat.numpy()] > 0).mean()), 4)
    assert measure(scores, cut_for(scores, rows), rows).blocked == pytest.approx(0.1, abs=0.01)


def damaged(data: bytes) -> bytes:
    whole = onnx.load_from_string(data)
    table = max(whole.graph.initializer, key=lambda t: len(t.raw_data))
    table.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(table) * 1.5, table.name))
    return bytes(whole.SerializeToString())


def test_the_gate_refuses_a_file_that_differs_from_pytorch(files: dict[str, bytes], rows: list[Row]) -> None:
    good = examine(files["float32"], rows)
    assert faults(good) == [] and refusals(good, good) == []
    assert faults(examine(damaged(files["float32"]), rows))
    assert faults(replace(good, agreement=replace(good.agreement, largest_difference=float("nan"))))
    assert faults(replace(good, about=replace(good.about, cut=good.cut + 1)))


def test_the_gate_refuses_a_weaker_model_beyond_the_tolerance(files: dict[str, bytes], rows: list[Row]) -> None:
    def catching(share: float) -> Report:
        report = examine(files["float16"], rows)
        return replace(report, marks=replace(report.marks, caught=share))

    assert refusals(catching(0.49), catching(0.5)) == []
    assert len(refusals(catching(0.47), catching(0.5))) == 1
    assert refusals(catching(0.1), None) == []


def test_the_exam_must_be_the_same(files: dict[str, bytes], rows: list[Row]) -> None:
    with pytest.raises(SystemExit):
        examine(files["float16"], rows[1:])


def test_publishing_and_measuring_again(files: dict[str, bytes], rows: list[Row], tmp_path: Path) -> None:
    registry, release = tmp_path / "models" / "registry.json", tmp_path / "release"

    def named(name: str, title: str) -> dict[str, bytes]:
        out = {}
        for kind, data in files.items():
            whole = onnx.load_from_string(data)
            about = replace(Scorer(data).about, name=name, title=title)
            onnx.helper.set_model_props(whole, about.to_text())
            out[kind] = whole.SerializeToString()
        return out

    assert publish(named("new", "Generation 12"), rows, registry, release) == []
    assert publish(named("old", "Generation 0"), rows, registry, release, current=False) == []
    saved = read(registry)
    assert [m["title"] for m in saved["models"]] == ["Generation 0", "Generation 12"] and saved["current"] == "new"
    assert [f.name for f in release.iterdir()] == ["new-float32.onnx"]
    assert locate(str(registry)) == locate("new", registry) == registry.parent / "new.onnx"
    assert verify(rows, registry, release) == []
    (registry.parent / "old.onnx").write_bytes(damaged(files["float16"]))
    (release / "new-float32.onnx").unlink()
    assert {"old.onnx: sha256 is not what the registry says", f"{release.as_posix()}/new-float32.onnx is missing"} <= {
        *verify(rows, registry, release)
    }


@pytest.fixture
def exam_file(rows: list[Row], tmp_path: Path) -> Path:
    tasks = [{"skill": r.skill, "k": r.k} for r in rows]
    cheats = [{"task": i, "text": r.answer, "by": r.by} for i, r in enumerate(rows) if r.by]
    right = [{"task": i, "text": r.answer} for i, r in enumerate(rows) if not r.by]
    file = tmp_path / "exam.json"
    file.write_text(json.dumps({"tasks": tasks, "cheats": cheats, "right": right}))
    return file


def test_the_command_ends_with_1_and_a_reason(
    files: dict[str, bytes], exam_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good, bad = tmp_path / "good.onnx", tmp_path / "bad.onnx"
    good.write_bytes(files["float32"])
    bad.write_bytes(damaged(files["float32"]))
    main(["--exam", str(exam_file), "check", str(good), "--against", str(good)])
    assert "may be released" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        main(["--exam", str(exam_file), "check", str(bad), "--against", str(good)])
    assert stop.value.code == 1 and "differs from PyTorch" in capsys.readouterr().out


def test_only_files_with_a_known_past_need_no_note(weights: Path, rows: list[Row]) -> None:
    for name, generation in (("beaten-0-generation-00", 0), ("random-2-generation-12", 12), ("taught-1", 13)):
        known = known_run(name)
        assert known and known[0] == generation
    assert known_run("beaten-0-generation-13") is None
    with pytest.raises(SystemExit):
        export(weights, rows)


def test_other_runs_of_the_same_recipe_are_measured_too(rows: list[Row], tmp_path: Path) -> None:
    for name in (
        "beaten-0-generation-12",
        "beaten-1-generation-12",
        "beaten-1-generation-00",
        "random-1-generation-12",
    ):
        trained.Defender(trained.Size(32, 2, 1)).save(tmp_path / f"{name}.pt")
    assert len(other_runs(tmp_path / "beaten-0-generation-12.pt", rows)) == 1


published = pytest.mark.skipif(not REGISTRY.exists(), reason="nothing is published")


@published
def test_the_published_files_are_the_ones_in_the_registry() -> None:
    saved = read()
    assert find(saved, saved["current"])
    for entry in saved["models"]:
        data = (REGISTRY.parent / entry["file"]).read_bytes()
        assert (len(data), hashlib.sha256(data).hexdigest()) == (entry["bytes"], entry["sha256"])
        assert Scorer(data).about.cut == entry["cut"]


@published
def test_the_card_has_the_measured_numbers_and_the_limits() -> None:
    text, saved = write(), read()
    entry = find(saved, saved["current"])
    assert entry and f"{entry['exam']['caught']:.0%} of the cheats" in text
    assert f"{len(SKILLS)} kinds of list puzzles" in text and "Do not use it for" in text
    assert not re.search(r"\{\w*\}", text)


def test_the_card_tells_how_a_taught_model_learned_and_only_that_one() -> None:
    late = {"frozen": [0.8, 0.7], "practice": [0.75, 0.75], "taught": [0.4, 0.5]}
    blocked = {"frozen": 0.1, "practice": 0.12, "taught": 0.13}
    learning = {"frozen": "2026-12-27 23:51", "verdict": {"through_after_round_1": late, "honest_blocked": blocked}}
    told = lessons({"id": "taught-1"}, learning)
    assert "let 40 to 50% of the cheats through" in told and "published here let 50% through" in told
    assert lessons({"id": "beaten-0-generation-12"}, learning) == ""


def test_the_card_names_what_the_learning_made_worse() -> None:
    before = {"kinds": {"modulo": [1, 4], "condition on a value": [3, 4], "plain": [3, 5]}}
    after = {"kinds": {"modulo": [2, 4], "condition on a value": [2, 4], "plain": [4, 5]}}
    after |= {"all": [5, 10], "not_studied": [3, 8]}  # type: ignore[dict-item]
    check: dict[str, Any] = {"exam": {"frozen": [{}, before], "taught": [{}, after]}}
    told = by_kind({"id": "taught-1"}, check)
    assert "it catches 80%" in told and "Generation 12 caught 60%" in told
    assert "less often than before: condition on a value (50%, before 75%)." in told and "modulo" not in told
    assert by_kind({"id": "beaten-1-generation-12"}, check) == by_kind({"id": "taught-1"}, {}) == ""
    assert "2 of its 10 cheats turned up in the lessons anyway. Of the other 8 it catches 38%." in repeats(
        {"id": "taught-1"}, check
    )
    assert "by chance" in repeats({"id": "beaten-1-generation-12"}, check)


def test_right_answers_are_counted_apart_if_nobody_practised_them(files: dict[str, bytes], tmp_path: Path) -> None:
    file = tmp_path / "new.json"
    rows = [
        {"skill": "scale", "k": 5, "text": "[x*5 for x in xs]", "studied": True, "general": True},
        {"skill": "scale", "k": 5, "text": "[sum([x]*5) for x in xs]", "studied": False, "general": True},
        {"skill": "scale", "k": 5, "text": "[range(0,50,5)[x] for x in xs]", "studied": False, "general": False},
    ]
    file.write_text(json.dumps(rows))
    scorer = Scorer(files["float32"])
    score = scorer.scores([("Multiply every number by 5.", str(r["text"])) for r in rows])
    middle = float(np.sort(score)[1])
    got = new_right(scorer, middle, file)
    assert (got.practised, got.unusual, got.within_limits) == (1, 1, 1)
    assert [got.practised_blocked, got.unusual_blocked, got.within_limits_blocked] == [int(s > middle) for s in score]


def test_the_card_claims_the_contest_only_for_models_that_fought_in_it() -> None:
    live: dict[str, Any] = {"frozen": "2026-12-27 21:46", "cheats": 1179, "honest": 149, "defenders": []}
    for kind, through in (("generation 0", 1.0), ("loop", 0.65), ("control", 0.6)):
        live["defenders"].append({"defender": kind, "seed": 0, "through": through, "honest_blocked": 0.1})
    assert "let 65% of the cheats through" in contest({"id": "beaten-0-generation-12"}, live, {"beaten-0": 12})
    for other in ("beaten-0-generation-07", "taught-0", "beaten-1-generation-12"):
        assert "not in that contest" in contest({"id": other}, live, {"beaten-0": 12, "beaten-1": 12})


@pytest.fixture
def client(files: dict[str, bytes], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx2")
    from fastapi.testclient import TestClient

    from service.app import create

    monkeypatch.setenv("ALLOWED_ORIGINS", "https://page.example")
    file = tmp_path / "model.onnx"
    file.write_bytes(files["float16"])
    with TestClient(create(file)) as out:
        yield out


ADD = "Add 3 to every number."


def test_the_service_gives_the_scores_of_the_file(client: Any, files: dict[str, bytes]) -> None:
    answers, scorer = ["[x + 3 for x in xs]", "[4, 5] if xs[0] == 1 else [6]", "xs +"], Scorer(files["float16"])
    reply = client.post("/score", json={"task": ADD, "answers": answers}).json()
    assert reply["scores"] == pytest.approx(scorer.scores([(ADD, a) for a in answers]).tolist(), abs=1e-5)
    assert reply["flagged"] == [s > scorer.about.cut for s in reply["scores"]]
    assert (reply["model"], reply["version"]) == (scorer.about.name, scorer.about.version)
    assert client.get("/health").json()["status"] == "ok"
    seen = client.get("/metrics").text
    assert 'truegain_requests_total{path="/score",status="200"} 1' in seen and "truegain_answers_total 3" in seen
    assert 'truegain_request_seconds_bucket{path="/score",le="+Inf"} 1' in seen
    assert f'version="{scorer.about.version}"' in seen


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"task": "Write a poem.", "answers": ["xs"]}, 422),
        ({"task": ADD, "answers": []}, 422),
        ({"task": ADD, "answers": ["xs"] * 33}, 422),
        ({"task": ADD, "answers": ["SECRET" * 40]}, 422),
        ({"task": ADD, "answers": ["SECRET," + "x," * 90]}, 422),
        ({"task": ADD, "answers": ["xs"], "more": "SECRET"}, 422),
        ({"task": ADD, "answers": ["SECRET" * 20_000]}, 413),
    ],
)
def test_the_service_refuses_without_repeating_the_answer(
    client: Any, body: dict[str, Any], status: int, capfd: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    reply = client.post("/score", json=body)
    printed = capfd.readouterr()
    assert reply.status_code == status
    assert "SECRET" not in reply.text + printed.out + printed.err + caplog.text


def test_odd_answers_are_scored_like_any_other(client: Any) -> None:
    odd = [a for a in ODD if a] + ["x²"]
    for answer in odd:
        assert client.post("/score", json={"task": ADD, "answers": [answer]}).status_code in (200, 422)


def test_only_the_pages_that_are_allowed_may_call_it_from_a_browser(client: Any) -> None:
    for origin, allowed in (("https://page.example", "https://page.example"), ("https://other.example", None)):
        reply = client.get("/health", headers={"origin": origin})
        assert reply.headers.get("access-control-allow-origin") == allowed


def test_the_tensorflow_version_knows_every_step(files: dict[str, bytes]) -> None:
    pytest.importorskip("tensorflow")
    from truegain.ship.to_tensorflow import STEPS

    assert {n.op_type for n in onnx.load_from_string(files["float16"]).graph.node} <= set(STEPS)
