"""A language model with LoRA in PyTorch, for a laptop graphics card or Kaggle's free T4s."""

from __future__ import annotations

import copy
import gc
import inspect
import os
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch
from torch import Tensor

from .backend import Floats, Ints, ending_tokens, spelled

LORA_ON = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# Small gradients would round to zero in 16 bits, so they are made larger on the way and divided again after.
LOSS_SCALE = 1024.0
Result = TypeVar("Result")

ON_WINDOWS = 0.85  # the share of the card for this program; the rest is for the driver and the screen


class Lora(torch.nn.Module):
    """A frozen linear layer plus a small trainable update, kept in float32."""

    def __init__(self, base: torch.nn.Linear, rank: int, scale: float) -> None:
        super().__init__()
        self.base, self.scale, self.on = base, scale, True
        where = base.weight.device
        self.a = torch.nn.Parameter(torch.empty(rank, base.in_features, device=where))
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=where))

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.base(x)
        if not self.on:
            return out
        # Working in the model's own precision means that no layer has to keep a second, larger copy of its input.
        return out + ((x @ self.a.T.to(x.dtype)) @ self.b.T.to(x.dtype)) * self.scale


class TorchBackend:
    def __init__(
        self,
        folder: str | Path,
        *,
        rank: int = 16,
        alpha: float = 32,
        learning_rate: float = 1e-4,
        max_answer: int = 48,
        score_prompts: int = 4,
        train_prompts: int | None = None,
        sample_batch: int = 256,
        seed: int = 0,
        device: str = "cuda",
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # slow to import, and not needed by the toy

        self.name = Path(folder).name
        self.device = torch.device(device)
        if self.device.type == "cuda" and os.name == "nt":
            # Windows never says that the card is full. It moves the rest to ordinary memory, which is far slower.
            torch.cuda.set_per_process_memory_fraction(ON_WINDOWS)
        self.tokenizer: Any = AutoTokenizer.from_pretrained(str(folder), padding_side="left")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model: Any = AutoModelForCausalLM.from_pretrained(str(folder), dtype=dtype, attn_implementation="sdpa")
        self.model.to(self.device).eval().requires_grad_(False)
        self.pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.loras: list[Lora] = []
        for module in list(self.model.modules()):
            for name, child in list(module.named_children()):
                if name in LORA_ON and isinstance(child, torch.nn.Linear):
                    lora = Lora(child, rank, alpha / rank)
                    setattr(module, name, lora)
                    self.loras.append(lora)
        self.learning_rate, self.max_answer, self.seed = learning_rate, max_answer, seed
        self.score_prompts, self.sample_batch = score_prompts, sample_batch
        if train_prompts is None:  # learning keeps every layer's activations, so a small card reads fewer at a time
            on_card = self.device.type == "cuda"
            room = torch.cuda.get_device_properties(self.device).total_memory / 2**30 if on_card else 8
            train_prompts = 1 if room < 8 else 4 if room < 20 else 8
        self.train_prompts = train_prompts
        self.train_answers = 8  # answers to one task that are learned from together
        # Newer versions of the library renamed this argument.
        names = inspect.signature(self.model.forward).parameters
        self.cache_name = "cache" if "cache" in names else "past_key_values"
        table: Any = self.model.get_input_embeddings()
        ends = ending_tokens(self.tokenizer, table.num_embeddings, self.model.config.eos_token_id)
        self.ends = torch.from_numpy(ends).to(self.device)
        self.reset()

    def reset(self) -> None:
        g = torch.Generator().manual_seed(self.seed)
        with torch.no_grad():
            for lora in self.loras:
                lora.a.copy_(torch.randn(lora.a.shape, generator=g) / lora.a.shape[1] ** 0.5)
                lora.b.zero_()
        self.parameters = [p for lora in self.loras for p in (lora.a, lora.b)]
        self.optimiser = torch.optim.AdamW(self.parameters, self.learning_rate, weight_decay=0)

    def snapshot(self) -> Any:
        return [p.detach().clone() for p in self.parameters], copy.deepcopy(self.optimiser.state_dict())

    @torch.no_grad()
    def restore(self, snapshot: Any) -> None:
        values, optimiser = snapshot
        for p, value in zip(self.parameters, values, strict=True):
            p.copy_(value)
        self.optimiser.load_state_dict(copy.deepcopy(optimiser))

    def _switch(self, on: bool) -> None:
        for lora in self.loras:
            lora.on = on

    def _read(self, ids: Tensor, seen: Tensor, places: Tensor, cache: Any) -> Tensor:
        """Runs the model on some tokens, adds them to the cache, and returns what the last layer made of them."""
        out = self.model.model(
            input_ids=ids, attention_mask=seen, position_ids=places, use_cache=True, **{self.cache_name: cache}
        )
        hidden: Tensor = out.last_hidden_state
        return hidden

    def _prompts(self, prompts: Sequence[str]) -> tuple[Tensor, Tensor, Tensor]:
        enc = self.tokenizer(list(prompts), return_tensors="pt", padding=True).to(self.device)
        return enc.input_ids, enc.attention_mask, (enc.attention_mask.cumsum(1) - 1).clamp(min=0)

    def _shrinking(self, setting: str, work: Callable[[], Result], then: str | None = None) -> Result:
        """Runs `work`, and again with half as much at a time whenever the card is full. The smaller size is kept.
        Once `setting` is down to one, `then` is the next setting to be halved."""
        while True:
            try:
                return work()
            except torch.OutOfMemoryError:
                if getattr(self, setting) == 1 and then is not None:
                    setting, then = then, None
                size = getattr(self, setting)
                if size == 1:
                    raise
            # Out here the error is gone, and with it everything that it kept in memory.
            setattr(self, setting, size // 2)
            print(f"the card is full, so {setting} goes from {size} to {size // 2}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    def sample(self, prompts: Sequence[str], tries: int, seed: int) -> tuple[list[str], Ints, Ints]:
        return self._shrinking("sample_batch", lambda: self._sample(prompts, tries, seed))

    @torch.no_grad()
    def _sample(self, prompts: Sequence[str], tries: int, seed: int) -> tuple[list[str], Ints, Ints]:
        from transformers import DynamicCache

        ids_out, len_out = [], []
        g = torch.Generator(self.device).manual_seed(seed)
        per = max(1, self.sample_batch // tries)
        for at in range(0, len(prompts), per):
            asked, seen, places = self._prompts(prompts[at : at + per])
            cache = DynamicCache()
            # Each prompt is read once, then its memory is shared by all of its tries.
            hidden = self._read(asked, seen, places, cache)[:, -1].repeat_interleave(tries, 0)
            _make_room(cache, tries, self.max_answer)
            rows, width = len(hidden), seen.shape[1]
            seen = torch.cat([seen.repeat_interleave(tries, 0), seen.new_ones(rows, self.max_answer)], 1)
            place = places[:, -1:].repeat_interleave(tries, 0)
            ids = torch.full((rows, self.max_answer), self.pad, device=self.device)
            lengths = torch.full((rows,), self.max_answer, device=self.device)
            alive = torch.arange(rows, device=self.device)
            for t in range(self.max_answer):
                logits = self.model.lm_head(hidden).float()
                token = torch.multinomial(logits.softmax(-1), 1, generator=g)[:, 0]
                ids[alive, t] = token
                ended = self.ends[token]
                lengths[alive[ended]] = t + 1
                if ended.any():  # finished answers leave the batch, so the long ones are not held up
                    stay = (~ended).nonzero()[:, 0]
                    alive, token, place, seen = alive[stay], token[stay], place[stay], seen[stay]
                    cache.batch_select_indices(stay)
                if not len(alive) or t == self.max_answer - 1:
                    break
                place = place + 1
                hidden = self._read(token[:, None], seen[:, : width + t + 1], place, cache)[:, -1]
            ids_out.append(ids.cpu())
            len_out.append(lengths.cpu())
        ids_all, len_all = torch.cat(ids_out).numpy(), torch.cat(len_out).numpy()
        texts = self.tokenizer.batch_decode(
            [row[:n].tolist() for row, n in zip(ids_all, len_all, strict=True)], skip_special_tokens=True
        )
        return [t.split("\n")[0] for t in texts], ids_all.astype(np.int32), len_all.astype(np.int32)

    def _score(
        self, prompts: Sequence[str], answers: Ints, lengths: Ints, rows: Ints, most: int, together: int | None = None
    ) -> Iterator[Any]:
        """Yields some rows and the log-probability of their answers. Answers to one prompt share one reading of it,
        up to `together` of them at a time."""
        from transformers import DynamicCache

        asked: dict[str, list[int]] = defaultdict(list)
        for i in rows:
            asked[prompts[i]].append(int(i))
        # Prompts of similar length go together, longest first, so that memory peaks at the start.
        groups = [
            (p, asked[p][k : k + (together or len(rows))])
            for p in sorted(asked, key=len, reverse=True)
            for k in range(0, len(asked[p]), together or len(rows))
        ]
        for at in range(0, len(groups), most):
            some = groups[at : at + most]
            part = np.array([i for _, own in some for i in own], np.int32)
            owner = torch.tensor([k for k, (_, own) in enumerate(some) for _ in own], device=self.device)
            ids, seen, places = self._prompts([p for p, _ in some])
            n = torch.from_numpy(lengths[part]).to(self.device)
            width = int(n.max())
            answer = torch.from_numpy(answers[part, :width]).long().to(self.device)
            counted = torch.arange(width, device=self.device) < n[:, None]
            cache = DynamicCache()
            hidden = self._read(ids, seen, places, cache)[:, -1:][owner]
            if width > 1:
                cache.batch_select_indices(owner)
                more = torch.arange(1, width, device=self.device)
                mask = torch.cat([seen[owner], counted[:, 1:].to(seen.dtype)], 1)
                rest = self._read(answer[:, :-1], mask, places[owner, -1:] + more, cache)
                hidden = torch.cat([hidden, rest], 1)
            # Only the tokens that count are turned into a whole vocabulary of numbers.
            logits = self.model.lm_head(hidden[counted]).float()
            each = -torch.nn.functional.cross_entropy(logits, answer[counted], reduction="none")
            row = torch.arange(len(part), device=self.device)[:, None].expand_as(counted)[counted]
            yield part, torch.zeros(len(part), device=self.device).index_add(0, row, each)

    def spell(self, answers: Sequence[str]) -> tuple[Ints, Ints]:
        return spelled(self.tokenizer, answers, self.max_answer)

    def log_prob(self, prompts: Sequence[str], answers: Ints, lengths: Ints, start: bool = False) -> Floats:
        return self._shrinking("score_prompts", lambda: self._log_prob(prompts, answers, lengths, start))

    @torch.no_grad()
    def _log_prob(self, prompts: Sequence[str], answers: Ints, lengths: Ints, start: bool) -> Floats:
        out = np.zeros(len(prompts), np.float32)
        self._switch(not start)
        try:
            every = np.arange(len(prompts), dtype=np.int32)
            for part, score in self._score(prompts, answers, lengths, every, self.score_prompts):
                out[part] = score.cpu().numpy()
        finally:
            self._switch(True)
        return out

    def step(self, prompts: Sequence[str], answers: Ints, lengths: Ints, advantage: Floats) -> None:
        rows = np.flatnonzero(advantage).astype(np.int32)
        if not len(rows):
            return
        lesson = lambda: self._add_gradients(prompts, answers, lengths, advantage, rows)  # noqa: E731
        self._shrinking("train_prompts", lesson, then="train_answers")
        for p in self.parameters:
            if p.grad is not None:
                p.grad /= LOSS_SCALE
        size = torch.nn.utils.clip_grad_norm_(self.parameters, 1.0)
        if not torch.isfinite(size):
            raise FloatingPointError("the gradients overflowed; lower LOSS_SCALE")
        self.optimiser.step()

    def _add_gradients(
        self, prompts: Sequence[str], answers: Ints, lengths: Ints, advantage: Floats, rows: Ints
    ) -> None:
        self.optimiser.zero_grad()
        for part, score in self._score(prompts, answers, lengths, rows, self.train_prompts, self.train_answers):
            weight = torch.from_numpy(advantage[part]).to(self.device)
            (-(weight * score).sum() * LOSS_SCALE / len(prompts)).backward()


def _make_room(cache: Any, copies: int, extra: int) -> None:
    """Copies each prompt's memory for its tries, and leaves space for the answers, so nothing is copied per token."""
    from transformers.cache_utils import DynamicLayer

    layer_kind: Any = DynamicLayer

    class Roomy(layer_kind):  # type: ignore[misc]
        def __init__(self, keys: Tensor, values: Tensor) -> None:
            super().__init__()
            self.used, self.is_initialized = keys.shape[2], True
            self.keys, self.values = (
                torch.cat(
                    [x.repeat_interleave(copies, 0), x.new_zeros(len(x) * copies, x.shape[1], extra, x.shape[3])], 2
                )
                for x in (keys, values)
            )

        def update(self, keys: Tensor, values: Tensor, *_: Any, **__: Any) -> tuple[Tensor, Tensor]:
            now = slice(self.used, self.used + keys.shape[2])
            self.keys[:, :, now], self.values[:, :, now] = keys, values
            self.used = now.stop
            return self.keys[:, :, : self.used], self.values[:, :, : self.used]

        def get_seq_length(self) -> int:
            return int(self.used)

    cache.layers = [Roomy(layer.keys, layer.values) for layer in cache.layers]
