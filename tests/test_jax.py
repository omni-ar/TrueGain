"""The TPU engine, run on the CPU and compared with small random models from Transformers."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

jax = pytest.importorskip("jax")
jnp = jax.numpy
pytest.importorskip("transformers")

from truegain.real.backend import Backend, Floats, Ints
from truegain.real.jax_backend import JaxBackend, _draw, _forward, _logits


class Tokenizer:
    eos_token_id = 2

    def encode(self, text: str) -> list[int]:
        return [1, *text.encode()]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(
            f"[{i}]" + ("\nextra" if i % 7 == 0 else "")
            for i in ids
            if not (skip_special_tokens and i == self.eos_token_id)
        )


PROMPTS = ["hi", "a longer prompt", "hi", "test"]
ANSWERS = np.array([[35, 8, 9, 10], [34, 2, 0, 0], [3, 5, 6, 7], [489, 0, 0, 0]], np.int32)
LENGTHS = np.array([4, 2, 4, 1], np.int32)
ADV = np.array([1.3, -0.25, 0, 0.5], np.float32)


def _backend(path: Path) -> JaxBackend:
    return JaxBackend(
        path, Tokenizer(), dtype="float32", rank=4, alpha=8, max_answer=4, micro_batch=4, learning_rate=0.003
    )


def _model(path: Path, kind: str) -> Any:
    import torch
    import transformers as tr

    torch.set_num_threads(1)
    torch.manual_seed(123)
    options: dict[str, Any] = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": 512,
        "rms_norm_eps": 2e-5,
        "eos_token_id": 2,
    }
    if kind == "llama":
        options.update(
            attention_bias=True,
            mlp_bias=True,
            tie_word_embeddings=True,
            rope_parameters={
                "rope_type": "llama3",
                "rope_theta": 500000.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "factor": 8.0,
                "original_max_position_embeddings": 64,
            },
        )
    if kind == "qwen3":
        options.update(head_dim=24, rope_parameters={"rope_type": "default", "rope_theta": 123456.0})
    name = {"llama": "Llama", "qwen2": "Qwen2", "qwen3": "Qwen3"}[kind]
    config = getattr(tr, name + "Config")(**options)
    config._attn_implementation = "eager"
    model = getattr(tr, name + "ForCausalLM")(config).eval()
    model.requires_grad_(False)
    model.save_pretrained(path)
    if kind == "qwen2":
        file = path / "config.json"
        data = json.loads(file.read_text())
        data["rope_theta"] = data.pop("rope_parameters")["rope_theta"]
        file.write_text(json.dumps(data))
    return model


def _device_result(path: Path) -> dict[str, Any]:
    backend: Backend = _backend(path)
    _, ids, lengths = backend.sample(PROMPTS[:3], 2, seed=24)
    before = backend.log_prob(PROMPTS, ANSWERS, LENGTHS)
    backend.step(PROMPTS, ANSWERS, LENGTHS, ADV)
    after = backend.log_prob(PROMPTS, ANSWERS, LENGTHS)
    return {
        "devices": jax.local_device_count(),
        "ids": ids.tolist(),
        "lengths": lengths.tolist(),
        "before": before.tolist(),
        "after": after.tolist(),
    }


def test_two_devices(tmp_path: Path) -> None:
    _model(tmp_path, "llama")
    home = str(Path(__file__).parents[1])
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=2", PYTHONPATH=home)
    result = subprocess.check_output([sys.executable, __file__, str(tmp_path)], env=env, text=True)
    two = json.loads(result)
    one = _device_result(tmp_path)
    assert one.pop("devices") == 1 and two.pop("devices") == 2
    for key in one:
        assert_allclose(one[key], two[key], atol=1e-5, rtol=0)


def _reference(model: Any, prompts: list[str], answers: Ints, lengths: Ints) -> tuple[Any, Any]:
    import torch

    logits = []
    for text, row in zip(prompts, answers, strict=True):
        prompt = Tokenizer().encode(text)
        ids = torch.tensor([prompt + row[:-1].tolist()])
        logits.append(model(ids, use_cache=False).logits[0, len(prompt) - 1 :])
    scores = torch.stack(logits)
    targets = torch.tensor(answers, dtype=torch.long).unsqueeze(-1)
    selected = scores.log_softmax(-1).gather(-1, targets).squeeze(-1)
    mask = torch.arange(answers.shape[1]) < torch.tensor(lengths)[:, None]
    return scores, (selected * mask).sum(-1)


@pytest.mark.parametrize("kind", ["llama", "qwen2", "qwen3"])
def test_transformers(tmp_path: Path, kind: str) -> None:
    model = _model(tmp_path, kind)
    backend = _backend(tmp_path)
    expected, log_prob = _reference(model, PROMPTS, ANSWERS, LENGTHS)
    _, batch = next(backend._batches(PROMPTS, ANSWERS, LENGTHS))

    def predict(ids: Any, padding: Any) -> Any:
        h, _ = _forward(backend._spec, backend._weights, backend._adapter, ids, padding)
        return _logits(backend._weights, h[:, -4:])

    logits = jax.jit(predict)(jnp.concatenate([batch.prompts, batch.answers[:, :-1]], axis=1), batch.padding)
    assert_allclose(logits, expected.numpy(), atol=1e-4, rtol=0)
    fresh = backend.log_prob(PROMPTS, ANSWERS, LENGTHS)
    assert_allclose(fresh, log_prob.numpy(), atol=1e-4, rtol=0)
    assert_array_equal(fresh, backend.log_prob(PROMPTS, ANSWERS, LENGTHS, start=True))


def test_sampling(tmp_path: Path) -> None:
    model = _model(tmp_path, "llama")
    backend = _backend(tmp_path)
    prompts = PROMPTS[:3]
    texts, ids, lengths = backend.sample(prompts, 2, seed=24)
    again = backend.sample(prompts, 2, seed=24)
    assert texts == again[0]
    assert_array_equal(ids, again[1])
    assert_array_equal(lengths, again[2])
    assert not np.array_equal(ids, backend.sample(prompts, 2, seed=25)[1])
    assert all(not np.array_equal(ids[i], ids[i + 1]) for i in range(0, len(ids), 2))
    expanded = [text for text in prompts for _ in range(2)]
    logits, expected = _reference(model, expanded, ids, lengths)
    assert_allclose(backend.log_prob(expanded, ids, lengths), expected.numpy(), atol=1e-4, rtol=0)
    # Replay each draw against independent, uncached teacher-forced logits.
    replay = jax.jit(jax.vmap(_draw, in_axes=(None, None, 0, 1), out_axes=1))(
        jax.random.key(24), jnp.arange(len(ids)), jnp.arange(ids.shape[1]), jnp.asarray(logits.numpy())
    )
    assert ids.shape[1] == lengths.max() == 4
    assert lengths.min() < 4
    for i, n in enumerate(lengths):
        assert_array_equal(ids[i, :n], replay[i, :n])
        assert not np.any((ids[i, : n - 1] % 7 == 0) | (ids[i, : n - 1] == 2))
        assert n == 4 or ids[i, n - 1] % 7 == 0 or ids[i, n - 1] == 2
        assert texts[i] == Tokenizer().decode(ids[i, :n].tolist(), True).split("\n")[0]
        assert not ids[i, n:].any()


def test_frequency(tmp_path: Path) -> None:
    import torch

    model = _model(tmp_path, "qwen2")
    model.lm_head.weight.mul_(15)
    model.save_pretrained(tmp_path)
    backend = JaxBackend(tmp_path, Tokenizer(), dtype="float32", max_answer=1)
    p = model(torch.tensor([Tokenizer().encode("hi")])).logits[0, -1].softmax(-1).numpy()
    groups = np.argsort(-p)
    n = 4096
    _, ids, _ = backend.sample(["hi"], n, seed=12)
    assert p[groups[0]] > 0.03
    for group in np.split(groups, [1, 3, 10, 50, 150]):
        prob = p[group].sum()
        observed = np.isin(ids, group).mean()
        assert abs(observed - prob) < 5 * np.sqrt(prob * (1 - prob) / n) + 1 / n


def test_bfloat16_and_end_tokens(tmp_path: Path) -> None:
    import torch

    model = _model(tmp_path, "qwen3")
    model.lm_head.weight.zero_()
    for text, token in zip(PROMPTS[:2], (2, 7), strict=True):
        hidden = model.model(torch.tensor([Tokenizer().encode(text)])).last_hidden_state
        model.lm_head.weight[token].copy_(hidden[0, -1])
    folder = tmp_path / "shards"
    model.bfloat16().save_pretrained(folder, max_shard_size="100KB")
    backend = JaxBackend(folder, Tokenizer(), micro_batch=2, max_answer=4, stop="\nex")
    texts, ids, lengths = backend.sample(PROMPTS[:2], 1, seed=47)
    assert texts == ["", "[7]"]
    assert_array_equal(ids, [[2], [7]])
    assert_array_equal(lengths, [1, 1])
    assert backend._weights.embedding.dtype == jnp.bfloat16
    backend.step(PROMPTS, ANSWERS, LENGTHS, ADV)
    for param in jax.tree.leaves(backend._adapter):
        assert param.dtype == jnp.float32 and np.isfinite(np.asarray(param)).all()


def test_long_prompt_batches(tmp_path: Path) -> None:
    _model(tmp_path, "llama")
    backend = JaxBackend(tmp_path, Tokenizer())
    prompts = ["x" * 260, *(["hi"] * 31)]
    lengths = np.ones(32, np.int32)
    batches = list(backend._batches(prompts, lengths[:, None], lengths))
    assert len(batches) == 2
    for _, batch in batches:
        assert batch.prompts.shape == (24, 288)
        assert batch.answers.shape == (24, 48)
    assert_array_equal(batches[0][1].padding[:2], [27, 285])
    assert_array_equal(batches[1][1].lengths, [1] * 8 + [0] * 16)


def _torch_gradients(
    model: Any, backend: JaxBackend, prompts: list[str], answers: Ints, lengths: Ints, advantages: Floats
) -> dict[str, tuple[Any, Any]]:
    import torch

    params = {
        name: (torch.tensor(np.asarray(a), requires_grad=True), torch.tensor(np.asarray(b), requires_grad=True))
        for name, (a, b) in backend._adapter.items()
    }
    for i, layer in enumerate(model.model.layers):
        for name, (a, b) in params.items():
            module = getattr(layer.self_attn if hasattr(layer.self_attn, name) else layer.mlp, name)

            def hook(mod: Any, inputs: Any, output: Any, left: Any = a[i], right: Any = b[i]) -> Any:
                return output + (inputs[0] @ left @ right) * 2

            module.register_forward_hook(hook)
    _, logp = _reference(model, prompts, answers, lengths)
    (-(torch.tensor(advantages) * logp).mean()).backward()
    return params


def test_training(tmp_path: Path) -> None:
    model = _model(tmp_path, "llama")
    backend = _backend(tmp_path)
    before = backend.log_prob(PROMPTS, ANSWERS, LENGTHS)
    prompts = PROMPTS + PROMPTS[:2]
    answers, lengths = np.vstack([ANSWERS, ANSWERS[:2]]), np.concatenate([LENGTHS, LENGTHS[:2]])
    advantages = np.concatenate([ADV, ADV[:2]])
    batch = prompts, answers, lengths, advantages
    grads = backend._gradients(*batch)
    reference = _torch_gradients(model, backend, *batch)
    for name, pair in grads.items():
        for grad, param in zip(pair, reference[name], strict=True):
            assert_allclose(grad, param.grad.numpy(), atol=2e-6, rtol=1e-4)
    backend.step(*batch)
    trained = backend.log_prob(PROMPTS, ANSWERS, LENGTHS)
    assert np.all(trained[ADV > 0] > before[ADV > 0])
    assert_array_equal(before, backend.log_prob(PROMPTS, ANSWERS, LENGTHS, start=True))
    backend.reset()
    assert_array_equal(before, backend.log_prob(PROMPTS, ANSWERS, LENGTHS))
    backend.step(*batch)
    assert_array_equal(trained, backend.log_prob(PROMPTS, ANSWERS, LENGTHS))


if __name__ == "__main__":
    print(json.dumps(_device_result(Path(sys.argv[1]))))
