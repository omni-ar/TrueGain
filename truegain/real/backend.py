"""What the experiment needs from a language model, whatever hardware it runs on."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int32]
Bools = npt.NDArray[np.bool_]


def ending_tokens(tokenizer: Any, size: int, *more: Any, stop: str = "\n") -> Bools:
    """Marks every token that finishes an answer: anything with a line break in it, and the model's own end tokens.

    Both engines use this, so they agree on where an answer stops. `more` holds ids named in the model's settings.
    """
    ends = np.array([stop in tokenizer.decode([i]) for i in range(size)], np.bool_)
    for ids in (getattr(tokenizer, "eos_token_id", None), getattr(tokenizer, "all_special_ids", None), *more):
        for i in ids if isinstance(ids, list | tuple) else [ids]:
            if i is not None and i < size:
                ends[i] = True
    return ends


def spelled(tokenizer: Any, answers: Sequence[str], longest: int) -> tuple[Ints, Ints]:
    """Token ids and lengths of answers that nobody sampled, each ended by a line break, as `log_prob` wants them."""
    rows = [tokenizer.encode(a + "\n", add_special_tokens=False)[:longest] for a in answers]
    ids = np.zeros((len(rows), max(map(len, rows), default=0)), np.int32)
    for i, row in enumerate(rows):
        ids[i, : len(row)] = row
    return ids, np.array([len(r) for r in rows], np.int32)


class Backend(Protocol):
    """A model with a trainable adapter on top of frozen starting weights.

    `answers` is (batch, longest answer) of token ids, and `lengths` counts the real tokens in each row,
    including the token that ended the answer. Prompts are plain text.
    """

    name: str

    def sample(self, prompts: Sequence[str], tries: int, seed: int) -> tuple[list[str], Ints, Ints]:
        """`tries` answers per prompt, in prompt order. Returns the text before the first newline, ids and lengths."""
        ...

    def spell(self, answers: Sequence[str]) -> tuple[Ints, Ints]:
        """Token ids and lengths of written-out answers, for `log_prob`."""
        ...

    def log_prob(self, prompts: Sequence[str], answers: Ints, lengths: Ints, start: bool = False) -> Floats:
        """Summed log-probability of each answer after its prompt (one prompt per answer).

        With `start`, the adapter is switched off, which gives the starting model.
        """
        ...

    def step(self, prompts: Sequence[str], answers: Ints, lengths: Ints, advantage: Floats) -> None:
        """One optimiser step on -mean(advantage * log_prob). Rows with zero advantage may be skipped."""
        ...

    def snapshot(self) -> Any:
        """The adapter and the optimiser as they are now, so that a run can go on from here twice."""
        ...

    def restore(self, snapshot: Any) -> None: ...

    def reset(self) -> None:
        """Back to the starting model, with a fresh adapter and optimiser."""
        ...
