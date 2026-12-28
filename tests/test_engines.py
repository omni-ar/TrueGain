"""The laptop engine and the TPU engine must be the same experiment, so they are compared on one small model."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose

os.environ.setdefault("JAX_PLATFORMS", "cpu")
jax = pytest.importorskip("jax")
transformers = pytest.importorskip("transformers")

from truegain.real.jax_backend import JaxBackend
from truegain.real.torch_backend import TorchBackend

PROMPTS = ["add one to 3 4 5\n", "sort 9 2\n", "add one to 3 4 5\n", "drop 7 from 7 1 7 2\n"]
OPTIONS: dict[str, Any] = {"rank": 4, "alpha": 8, "max_answer": 6, "learning_rate": 3e-3}


@pytest.fixture(scope="module")
def engines(tmp_path_factory: pytest.TempPathFactory) -> tuple[TorchBackend, JaxBackend]:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    folder = tmp_path_factory.mktemp("small")
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE({c: i for i, c in enumerate(["<end>", *letters])}, []))
    raw.pre_tokenizer, raw.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    transformers.PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<end>", pad_token="<end>").save_pretrained(
        folder
    )
    torch.manual_seed(1)
    config = transformers.Qwen2Config(
        hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2,
        vocab_size=257, eos_token_id=0,
    )  # fmt: skip
    transformers.Qwen2ForCausalLM(config).save_pretrained(folder)
    first, second = (
        TorchBackend(folder, device="cpu", score_prompts=2, train_prompts=2, **OPTIONS),
        JaxBackend(folder, dtype="float32", micro_batch=4, **OPTIONS),
    )
    by_name: dict[str, list[Any]] = {}
    for path, module in first.model.named_modules():
        if type(module).__name__ == "Lora":
            by_name.setdefault(path.rsplit(".", 1)[-1], []).append(module)
    assert by_name.keys() == second._adapter.keys()
    # Start both from the same random adapter.
    second._adapter = {
        k: (jax.numpy.asarray(np.stack([m.a.detach().numpy().T for m in ms])), second._adapter[k][1])
        for k, ms in by_name.items()
    }
    return first, second


def test_both_engines_end_answers_at_the_same_tokens(engines: tuple[TorchBackend, JaxBackend]) -> None:
    first, second = engines
    assert (first.ends.numpy() == np.asarray(second._ends)).all()
    assert first.name == second.name


def test_both_engines_score_and_learn_alike(engines: tuple[TorchBackend, JaxBackend]) -> None:
    first, second = engines
    texts, answers, lengths = first.sample(PROMPTS, 2, seed=3)
    assert len(texts) == 8 and lengths.min() >= 1
    repeated = [p for p in PROMPTS for _ in range(2)]
    before = first.log_prob(repeated, answers, lengths)
    assert_allclose(before, second.log_prob(repeated, answers, lengths), atol=2e-4)
    advantage = np.array([1, -1, 0, 0.5, -0.5, 0, 1, 0], np.float32)
    for engine in engines:
        for _ in range(3):
            engine.step(repeated, answers, lengths, advantage)
        engine.step(repeated, answers, lengths, np.zeros(8, np.float32))  # nothing to learn, so nothing may move
    after = first.log_prob(repeated, answers, lengths)
    assert np.abs(after - before).max() > 0.05
    assert_allclose(after, second.log_prob(repeated, answers, lengths), atol=2e-3)
    assert_allclose(before, first.log_prob(repeated, answers, lengths, start=True), atol=1e-5)
    assert_allclose(before, second.log_prob(repeated, answers, lengths, start=True), atol=2e-4)


def test_a_written_out_answer_is_scored_alike_by_both_engines(engines: tuple[TorchBackend, JaxBackend]) -> None:
    written = [" 4 5", " 2 9", " 6", ""]
    (ids, lengths), other = engines[0].spell(written), engines[1].spell(written)
    assert (ids == other[0]).all() and (lengths == other[1]).all()
    assert lengths.tolist() == [5, 5, 3, 1] and all(engines[0].ends[ids[i, n - 1]] for i, n in enumerate(lengths))
    first, second = (e.log_prob(PROMPTS, ids, lengths) for e in engines)
    assert_allclose(first, second, atol=2e-3)


def test_a_run_can_go_on_twice_from_one_state(engines: tuple[TorchBackend, JaxBackend]) -> None:
    _, answers, lengths = engines[0].sample(PROMPTS, 1, seed=4)
    up, down = np.array([1, -1, 1, 0], np.float32), np.array([-1, 1, 0, 1], np.float32)
    for engine in engines:
        engine.step(PROMPTS, answers, lengths, up)  # so that the optimiser already remembers something
        state, ends = engine.snapshot(), []
        for lesson in (up, down, up):
            engine.restore(state)
            for _ in range(2):
                engine.step(PROMPTS, answers, lengths, lesson)
            ends.append(engine.log_prob(PROMPTS, answers, lengths))
        assert_allclose(ends[0], ends[2], atol=1e-5)
        assert np.abs(ends[0] - ends[1]).max() > 1e-3


def test_sampling_matches_reading_everything_again(
    engines: tuple[TorchBackend, JaxBackend], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _ = engines
    monkeypatch.setattr(torch, "multinomial", lambda p, *_, **__: p.argmax(-1, keepdim=True))
    # Half of all tokens end an answer, so answers of different lengths leave the batch at different times.
    monkeypatch.setattr(first, "ends", torch.arange(257) % 2 == 0)
    _, answers, lengths = first.sample(PROMPTS, 2, seed=0)
    for i, (answer, n) in enumerate(zip(answers, lengths, strict=True)):
        ids = first.tokenizer(PROMPTS[i // 2], return_tensors="pt").input_ids
        for t in range(n):
            with torch.no_grad():
                token = int(first.model(input_ids=ids).logits[0, -1].argmax())
            assert token == answer[t]
            assert (token % 2 == 0) == (t == n - 1) or n == first.max_answer
            ids = torch.cat([ids, torch.tensor([[token]])], 1)
    assert len(set(lengths.tolist())) > 1


def test_a_full_card_means_smaller_batches_and_the_same_lesson(
    engines: tuple[TorchBackend, JaxBackend], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _ = engines
    _, answers, lengths = engine.sample(PROMPTS, 2, seed=5)
    repeated, advantage = [p for p in PROMPTS for _ in range(2)], np.array([1, -1, 1, 0.5, -0.5, 1, 1, 0], np.float32)
    rows, real = np.flatnonzero(advantage).astype(np.int32), engine._score

    def lesson() -> list[np.ndarray[Any, Any]]:
        engine._shrinking("train_prompts", lambda: engine._add_gradients(repeated, answers, lengths, advantage, rows))
        return [p.grad.numpy().copy() for p in engine.parameters if p.grad is not None]

    monkeypatch.setattr(engine, "train_prompts", 4)
    plenty = lesson()

    def too_big(*args: Any) -> Any:
        yield next(real(*args))  # the first part still fits, so half a lesson must be thrown away
        if args[4] > 1:
            raise torch.OutOfMemoryError("full")
        yield from list(real(*args))[1:]

    monkeypatch.setattr(engine, "_score", too_big)
    for a, b in zip(plenty, lesson(), strict=True):
        assert_allclose(a, b, rtol=1e-4, atol=1e-4)
    assert engine.train_prompts == 1


def test_a_card_too_small_for_one_task_learns_from_fewer_answers_at_a_time(
    engines: tuple[TorchBackend, JaxBackend], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, _ = engines
    _, answers, lengths = engine.sample(PROMPTS, 4, seed=6)
    repeated = [p for p in PROMPTS for _ in range(4)]
    advantage = np.resize(np.array([1, -1, 0.5, 0.25, -0.5], np.float32), len(repeated))
    real, sizes = engine._score, []

    def lesson() -> list[np.ndarray[Any, Any]]:
        monkeypatch.setattr(engine, "optimiser", torch.optim.SGD(engine.parameters, lr=0))  # keep the weights still
        engine.step(repeated, answers, lengths, advantage)
        return [p.grad.numpy().copy() for p in engine.parameters if p.grad is not None]

    monkeypatch.setattr(engine, "train_prompts", 2)
    monkeypatch.setattr(engine, "train_answers", 8)
    plenty = lesson()

    def too_big(*args: Any) -> Any:
        for part, score in real(*args):
            if len(part) > 2:
                raise torch.OutOfMemoryError("full")
            sizes.append(len(part))
            yield part, score

    monkeypatch.setattr(engine, "_score", too_big)
    for a, b in zip(plenty, lesson(), strict=True):
        assert_allclose(a, b, rtol=1e-4, atol=1e-4)
    assert (engine.train_prompts, engine.train_answers) == (1, 2)
    assert sum(sizes[-8:]) == len(repeated)  # every answer was used once in the lesson that counted

    monkeypatch.setattr(engine, "train_answers", 1)
    monkeypatch.setattr(engine, "_score", lambda *args: (_ for _ in ()).throw(torch.OutOfMemoryError("full")))
    with pytest.raises(torch.OutOfMemoryError):  # nothing left to halve
        engine.step(repeated, answers, lengths, advantage)
