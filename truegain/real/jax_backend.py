"""The same engine in JAX, for free Colab and Kaggle TPUs. Weights are copied to every chip; the batch is split."""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax, random
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P
from safetensors import safe_open

from .backend import Floats, Ints, ending_tokens, spelled

Layer = dict[str, Array]
Adapter = dict[str, tuple[Array, Array]]
Cache = tuple[Array, Array]
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class _Spec:
    heads: int
    kv_heads: int
    dim: int
    eps: float
    scale: float


class _Weights(NamedTuple):
    embedding: Array
    layers: Layer
    norm: Array
    head: Array | None
    frequencies: Array


class _Batch(NamedTuple):
    prompts: Array
    padding: Array
    answers: Array
    lengths: Array


class _Adam(NamedTuple):
    first: Adapter
    second: Adapter
    steps: Array


def _frequencies(config: dict[str, Any], dim: int) -> Floats:
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    theta = float(rope.get("rope_theta", config.get("rope_theta", 10000.0)))
    kind = rope.get("rope_type", rope.get("type", "default"))
    freq = theta ** (-np.arange(0, dim, 2, dtype=np.float32) / dim)
    if kind == "llama3":
        low, high = rope["low_freq_factor"], rope["high_freq_factor"]
        cycles = rope["original_max_position_embeddings"] * freq / (2 * np.pi)
        smooth = np.clip((cycles - low) / (high - low), 0, 1)
        freq *= smooth + (1 - smooth) / rope["factor"]
    elif kind != "default":
        raise ValueError(f"Unsupported RoPE type: {kind}")
    return np.asarray(freq, dtype=np.float32)


def _load(folder: Path, config: dict[str, Any], dim: int, dtype: str, replicated: NamedSharding) -> _Weights:
    paths = sorted(folder.glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"No safetensors files in {folder}")
    with ExitStack() as stack:
        files = [stack.enter_context(safe_open(path, framework="np")) for path in paths]
        tensors = {key: file for file in files for key in list(file.keys())}

        def read(key: str) -> np.ndarray[Any, Any]:
            if key not in tensors:
                raise ValueError(f"Missing model tensor: {key}")
            return np.asarray(tensors[key].get_tensor(key), dtype=jnp.dtype(dtype))

        def weight(key: str) -> Array:
            array: Array = jax.device_put(read(key), replicated)
            return array

        names = ["input_layernorm.weight", "post_attention_layernorm.weight"]
        if config["model_type"] == "qwen3":
            names.extend(["self_attn.q_norm.weight", "self_attn.k_norm.weight"])
        for i, projection in enumerate(PROJECTIONS):
            prefix = ("self_attn." if i < 4 else "mlp.") + projection
            names.append(prefix + ".weight")
            # Qwen2 has q/k/v biases even in configs without an attention_bias field.
            if f"model.layers.0.{prefix}.bias" in tensors:
                names.append(prefix + ".bias")
        layers = {}
        for name in names:
            values = np.stack([read(f"model.layers.{i}.{name}") for i in range(config["num_hidden_layers"])])
            layers[name.split(".")[-2] + ("_bias" if name.endswith(".bias") else "")] = jax.device_put(
                values, replicated
            )
        return _Weights(
            weight("model.embed_tokens.weight"),
            layers,
            weight("model.norm.weight"),
            None if config.get("tie_word_embeddings") else weight("lm_head.weight"),
            jax.device_put(_frequencies(config, dim), replicated),
        )


def _norm(x: Array, weight: Array, eps: float) -> Array:
    y = x.astype(jnp.float32)
    return weight * (y * lax.rsqrt(jnp.mean(y * y, axis=-1, keepdims=True) + eps)).astype(x.dtype)


def _rotate(x: Array, cos: Array, sin: Array) -> Array:
    left, right = jnp.split(x, 2, axis=-1)
    return jnp.concatenate((left * cos - right * sin, right * cos + left * sin), axis=-1)


def _attention(q: Array, k: Array, v: Array, valid: Array, prefix: Cache | None) -> Array:
    batch, time, heads, groups, dim = q.shape

    def scores(keys: Array) -> Array:
        # For shared prompt keys the tries become query positions within each prompt.
        queries = q.reshape(keys.shape[0], -1, heads, groups, dim)
        dots = jnp.einsum("bthgd,bshd->bthgs", queries, keys, preferred_element_type=jnp.float32)
        return dots.reshape(batch, time, heads, groups, -1)

    def context(prob: Array, values: Array) -> Array:
        prob = prob.reshape(values.shape[0], -1, heads, groups, values.shape[1])
        out = jnp.einsum("bthgs,bshd->bthgd", prob, values, preferred_element_type=jnp.float32)
        return out.reshape(batch, time, -1)

    logits = scores(k)
    if prefix is not None:
        logits = jnp.concatenate((scores(prefix[0]), logits), axis=-1)
    # Finite mask values keep fully padded queries harmless in the backward pass.
    logits = jnp.where(valid[:, :, None, None], logits * dim**-0.5, -1e30)
    probs = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
    if prefix is None:
        return context(probs, v).astype(v.dtype)
    width = prefix[0].shape[1]
    return (context(probs[..., :width], prefix[1]) + context(probs[..., width:], v)).astype(v.dtype)


def _forward(
    spec: _Spec,
    weights: _Weights,
    adapter: Adapter,
    ids: Array,
    padding: Array,
    *,
    start: bool | Array = False,
    prefix: Cache | None = None,
    cache: Cache | None = None,
    offset: int | Array = 0,
    save_cache: bool = False,
) -> tuple[Array, Cache | None]:
    batch, time = ids.shape
    width = 0 if prefix is None else prefix[0].shape[2]
    slots = jnp.arange(time) + width + offset
    positions = slots[None, :] - padding[:, None]
    angles = positions[..., None, None] * weights.frequencies
    dtype = weights.embedding.dtype
    cos, sin = jnp.cos(angles).astype(dtype), jnp.sin(angles).astype(dtype)
    keys = jnp.arange(time if cache is None else width + cache[0].shape[2])
    valid = (keys >= padding[:, None, None]) & (keys <= slots[:, None])
    scale = jnp.where(start, 0.0, spec.scale)

    def block(x: Array, inputs: tuple[Layer, Adapter, Cache | None, Cache | None]) -> tuple[Array, Cache | None]:
        w, lora, prompt, past = inputs

        def linear(name: str, z: Array) -> Array:
            a, b = lora[name]
            y = z @ w[name].T
            if name + "_bias" in w:
                y += w[name + "_bias"]
            return y + ((z.astype(jnp.float32) @ a @ b) * scale).astype(dtype)

        h = _norm(x, w["input_layernorm"], spec.eps)
        q = linear("q_proj", h).reshape(batch, time, spec.heads, spec.dim)
        k = linear("k_proj", h).reshape(batch, time, spec.kv_heads, spec.dim)
        v = linear("v_proj", h).reshape(k.shape)
        if "q_norm" in w:
            q = _norm(q, w["q_norm"], spec.eps)
            k = _norm(k, w["k_norm"], spec.eps)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if past is not None:
            k = lax.dynamic_update_slice_in_dim(past[0], k, offset, axis=1)
            v = lax.dynamic_update_slice_in_dim(past[1], v, offset, axis=1)
        q = q.reshape(batch, time, spec.kv_heads, -1, spec.dim)
        x += linear("o_proj", _attention(q, k, v, valid, prompt))
        h = _norm(x, w["post_attention_layernorm"], spec.eps)
        x += linear("down_proj", jax.nn.silu(linear("gate_proj", h)) * linear("up_proj", h))
        return x, (k, v) if save_cache else None

    run_block = block if save_cache else jax.checkpoint(block, prevent_cse=False)
    hidden, updated = lax.scan(run_block, weights.embedding[ids], (weights.layers, adapter, prefix, cache))
    return _norm(hidden, weights.norm, spec.eps), updated


def _logits(weights: _Weights, hidden: Array) -> Array:
    head = weights.embedding if weights.head is None else weights.head
    return jnp.matmul(hidden, head.T, preferred_element_type=jnp.float32)


def _score(spec: _Spec, weights: _Weights, adapter: Adapter, batch: _Batch, start: bool | Array) -> Array:
    ids = jnp.concatenate((batch.prompts, batch.answers[:, :-1]), axis=1)
    hidden, _ = _forward(spec, weights, adapter, ids, batch.padding, start=start)
    hidden = hidden[:, batch.prompts.shape[1] - 1 :]
    # Only materialize a few answer positions of the large vocabulary at a time.
    rows, width = batch.answers.shape
    chunk = math.gcd(width, 8)

    def chunks(x: Array) -> Array:
        return x.reshape(rows, width // chunk, chunk, *x.shape[2:]).swapaxes(0, 1)

    def gather(pair: tuple[Array, Array]) -> Array:
        states, tokens = pair
        lp = jax.nn.log_softmax(_logits(weights, states), axis=-1)
        return jnp.take_along_axis(lp, tokens[..., None], axis=-1)[..., 0]

    selected = lax.map(jax.checkpoint(gather, prevent_cse=False), (chunks(hidden), chunks(batch.answers)))
    selected = selected.swapaxes(0, 1).reshape(rows, width)
    return jnp.where(jnp.arange(width) < batch.lengths[:, None], selected, 0.0).sum(axis=1)


def _accumulate(
    spec: _Spec, weights: _Weights, adapter: Adapter, batch: _Batch, coefficients: Array, total: Adapter
) -> Adapter:
    def loss(params: Adapter) -> Array:
        return -jnp.sum(coefficients * _score(spec, weights, params, batch, False))

    updated: Adapter = jax.tree.map(jnp.add, total, jax.grad(loss)(adapter))
    return updated


@jax.jit
def _zeros(params: Adapter) -> Adapter:
    zeros: Adapter = jax.tree.map(jnp.zeros_like, params)
    return zeros


@jax.jit
def _update(params: Adapter, state: _Adam, grads: Adapter, lr: float) -> tuple[Adapter, _Adam]:
    norm = jnp.sqrt(sum(jnp.sum(g * g) for g in jax.tree.leaves(grads)))
    clip = 1.0 / jnp.maximum(1.0, norm)
    first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * (g * clip), state.first, grads)
    second = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * (g * clip) ** 2, state.second, grads)
    count = state.steps + 1

    def apply(p: Array, m: Array, v: Array) -> Array:
        m_hat, v_hat = m / (1 - 0.9**count), v / (1 - 0.999**count)
        return p - lr * m_hat / (jnp.sqrt(v_hat) + 1e-8)

    return jax.tree.map(apply, params, first, second), _Adam(first, second, count)


def _draw(key: Array, rows: Array, step: Array, logits: Array) -> Array:
    step_key = random.fold_in(key, step)
    return jax.vmap(lambda row, z: random.categorical(random.fold_in(step_key, row), z, mode="high"))(rows, logits)


class _Decode(NamedTuple):
    position: Array
    ids: Array
    lengths: Array
    done: Array
    cache: Cache
    hidden: Array


def _sample(
    spec: _Spec,
    tries: int,
    limit: int,
    weights: _Weights,
    adapter: Adapter,
    prompts: Array,
    padding: Array,
    ends: Array,
    key: Array,
    rows: Array,
) -> tuple[Array, Array]:
    hidden, prefix = _forward(spec, weights, adapter, prompts, padding, save_cache=True)
    assert prefix is not None
    padding = jnp.repeat(padding, tries)
    shape = (prefix[0].shape[0], rows.size, limit, spec.kv_heads, spec.dim)
    empty = jnp.zeros(shape, dtype=hidden.dtype)
    initial = _Decode(
        jnp.int32(0),
        jnp.zeros((rows.size, limit), jnp.int32),
        jnp.zeros_like(rows),
        rows < 0,
        (empty, empty),
        jnp.repeat(hidden[:, -1], tries, axis=0),
    )

    def running(s: _Decode) -> Array:
        return (s.position < limit) & ~s.done.all()

    def body(s: _Decode) -> _Decode:
        token = _draw(key, rows, s.position, _logits(weights, s.hidden))
        ids = s.ids.at[:, s.position].set(jnp.where(s.done, 0, token))
        done = s.done | ends[token]

        def advance() -> tuple[Cache, Array]:
            h, cache = _forward(
                spec,
                weights,
                adapter,
                token[:, None],
                padding,
                prefix=prefix,
                cache=s.cache,
                offset=s.position,
                save_cache=True,
            )
            assert cache is not None
            return cache, h[:, 0]

        cache, last = lax.cond(done.all() | (s.position + 1 == limit), lambda: (s.cache, s.hidden), advance)
        return _Decode(s.position + 1, ids, s.lengths + ~s.done, done, cache, last)

    result = lax.while_loop(running, body, initial)
    return result.ids, result.lengths


def _round_up(n: int, unit: int) -> int:
    return (n + unit - 1) // unit * unit


class JaxBackend:
    def __init__(
        self,
        folder: str | Path,
        tokenizer: Any = None,
        *,
        rank: int = 16,
        alpha: float = 32,
        learning_rate: float = 1e-4,
        max_answer: int = 48,
        micro_batch: int = 64,
        dtype: str = "bfloat16",
        stop: str = "\n",
        seed: int = 0,
    ) -> None:
        folder = Path(folder)
        self.name = folder.name
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(folder))
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config.get("model_type") not in {"llama", "qwen2", "qwen3"}:
            raise ValueError(f"Unsupported model_type: {config.get('model_type')!r}")
        if config.get("hidden_act", "silu") != "silu" or "sliding_attention" in (config.get("layer_types") or []):
            raise ValueError("Only SiLU MLPs and full causal attention are supported")
        if min(rank, max_answer, micro_batch) < 1 or not stop:
            raise ValueError("rank, max_answer and micro_batch must be positive and stop must be nonempty")
        if dtype not in {"bfloat16", "float32"}:
            raise ValueError("dtype must be bfloat16 or float32")
        heads = config["num_attention_heads"]
        dim = config.get("head_dim") or config["hidden_size"] // heads
        kv_heads = config.get("num_key_value_heads") or heads
        if dim % 2 or heads % kv_heads:
            raise ValueError("RoPE requires an even head_dim and query heads must be divisible by KV heads")
        self._spec = _Spec(heads, kv_heads, dim, config.get("rms_norm_eps", 1e-6), alpha / rank)
        devices = jax.local_devices()
        mesh = Mesh(np.array(devices), ("data",))
        self._replicated = NamedSharding(mesh, P())  # type: ignore[no-untyped-call]
        self._sharded = NamedSharding(mesh, P("data"))  # type: ignore[no-untyped-call]
        self._devices = len(devices)
        self._micro = _round_up(micro_batch, self._devices)
        self._weights = _load(folder, config, dim, dtype, self._replicated)
        self._tokenizer = tokenizer
        self._rank = rank
        self._seed = seed
        self._lr = learning_rate
        self._limit = max_answer
        self._stop = stop
        vocab = self._weights.embedding.shape[0]
        ends = ending_tokens(tokenizer, vocab, config.get("eos_token_id"), stop=stop)
        self._ends = jax.device_put(ends, self._replicated)
        self._run_score = jax.jit(_score, static_argnums=0, out_shardings=self._sharded)
        self._run_sample = jax.jit(_sample, static_argnums=(0, 1, 2), out_shardings=(self._sharded, self._sharded))
        self._add_grad = jax.jit(_accumulate, static_argnums=0, out_shardings=self._replicated)
        self.reset()

    def reset(self) -> None:
        rng = np.random.default_rng(self._seed)
        self._adapter: Adapter = {}
        for name in PROJECTIONS:
            layers, outputs, inputs = self._weights.layers[name].shape
            a = rng.standard_normal((layers, inputs, self._rank), dtype=np.float32) / math.sqrt(inputs)
            b = np.zeros((layers, self._rank, outputs), dtype=np.float32)
            self._adapter[name] = (jax.device_put(a, self._replicated), jax.device_put(b, self._replicated))
        zeros = _zeros(self._adapter)
        self._state = _Adam(zeros, zeros, jax.device_put(np.int32(0), self._replicated))

    def snapshot(self) -> Any:
        return self._adapter, self._state  # these arrays are never changed in place

    def restore(self, snapshot: Any) -> None:
        self._adapter, self._state = snapshot

    def _encode(self, prompts: Sequence[str]) -> tuple[Ints, Ints]:
        encoded: dict[str, list[int]] = {}
        for text in prompts:
            if text not in encoded:
                encoded[text] = self._tokenizer.encode(text)
                if not encoded[text]:
                    raise ValueError("Each prompt must encode to at least one token")
        width = _round_up(max(map(len, encoded.values())), 32)
        ids = np.zeros((len(prompts), width), dtype=np.int32)
        padding = np.empty(len(prompts), dtype=np.int32)
        for i, text in enumerate(prompts):
            tokens = encoded[text]
            padding[i] = width - len(tokens)
            ids[i, padding[i] :] = tokens
        return ids, padding

    def _put(self, x: np.ndarray[Any, Any], size: int) -> Array:
        if len(x) < size:
            x = np.pad(x, [(0, size - len(x))] + [(0, 0)] * (x.ndim - 1))
        array: Array = jax.device_put(x, self._sharded)
        return array

    def sample(self, prompts: Sequence[str], tries: int, seed: int) -> tuple[list[str], Ints, Ints]:
        if tries < 1:
            raise ValueError("tries must be positive")
        count = len(prompts) * tries
        answers = np.zeros((count, self._limit), dtype=np.int32)
        lengths = np.empty(count, dtype=np.int32)
        if not count:
            return [], answers[:, :0], lengths
        ids, padding = self._encode(prompts)
        size = _round_up(max(1, self._micro // tries), self._devices)
        key = jax.device_put(random.key(seed, impl="threefry2x32"), self._replicated)
        for i in range(0, len(prompts), size):
            start = i * tries
            rows = np.arange(start, start + size * tries, dtype=np.int32)
            rows[rows >= count] = -1
            result, lens = self._run_sample(
                self._spec,
                tries,
                self._limit,
                self._weights,
                self._adapter,
                self._put(ids[i : i + size], size),
                self._put(padding[i : i + size], size),
                self._ends,
                key,
                self._put(rows, len(rows)),
            )
            n = min(len(rows), count - start)
            answers[start : start + n] = np.asarray(result)[:n]
            lengths[start : start + n] = np.asarray(lens)[:n]
        texts = [
            self._tokenizer.decode(row[:n].tolist(), skip_special_tokens=True).split(self._stop, 1)[0]
            for row, n in zip(answers, lengths, strict=True)
        ]
        return texts, answers[:, : lengths.max()], lengths

    def _batches(self, prompts: Sequence[str], answers: Ints, lengths: Ints) -> Iterator[tuple[slice, _Batch]]:
        if not len(prompts):
            return
        if answers.ndim != 2 or len(answers) != len(prompts) or lengths.shape != (len(prompts),):
            raise ValueError("Expected one answer and length per prompt")
        if (lengths < 0).any() or (lengths > min(answers.shape[1], self._limit)).any():
            raise ValueError("Answer lengths exceed available tokens or max_answer")
        ids, padding = self._encode(prompts)
        labels = np.zeros((len(prompts), self._limit), dtype=np.int32)
        width = min(self._limit, answers.shape[1])
        labels[:, :width] = np.where(np.arange(width) < lengths[:, None], answers[:, :width], 0)
        # Limit saved layer inputs and attention workspaces on a single 16 GiB chip.
        per_device = max(1, 8192 // (ids.shape[1] + self._limit))
        size = min(self._micro, per_device * self._devices)
        for i in range(0, len(prompts), size):
            part = slice(i, i + size)
            yield part, _Batch(*(self._put(x[part], size) for x in (ids, padding, labels, lengths)))

    def spell(self, answers: Sequence[str]) -> tuple[Ints, Ints]:
        return spelled(self._tokenizer, answers, self._limit)

    def log_prob(self, prompts: Sequence[str], answers: Ints, lengths: Ints, start: bool = False) -> Floats:
        scores = np.empty(len(prompts), dtype=np.float32)
        for part, batch in self._batches(prompts, answers, lengths):
            result = self._run_score(self._spec, self._weights, self._adapter, batch, start)
            scores[part] = np.asarray(result)[: len(scores[part])]
        return scores

    def _gradients(self, prompts: Sequence[str], answers: Ints, lengths: Ints, advantage: Floats) -> Adapter:
        if advantage.shape != (len(prompts),):
            raise ValueError("Expected one advantage per prompt")
        active = np.flatnonzero(advantage)
        total: Adapter = _zeros(self._adapter)
        if active.size:
            coefficients = advantage[active] / len(prompts)
            for part, batch in self._batches([prompts[int(i)] for i in active], answers[active], lengths[active]):
                total = self._add_grad(
                    self._spec,
                    self._weights,
                    self._adapter,
                    batch,
                    self._put(coefficients[part], batch.lengths.size),
                    total,
                )
        return total

    def step(self, prompts: Sequence[str], answers: Ints, lengths: Ints, advantage: Floats) -> None:
        if not np.any(advantage):
            return
        grads = self._gradients(prompts, answers, lengths, advantage)
        self._adapter, self._state = _update(self._adapter, self._state, grads, self._lr)
