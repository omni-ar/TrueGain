"""Makes a TensorFlow SavedModel out of one of our ONNX files, with the same weights and free batch and length.

    pip install tensorflow onnx onnxruntime
    python -m truegain.ship.to_tensorflow web/public/models/beaten-0-generation-12.onnx saved/defender

    net = tf.saved_model.load("saved/defender")
    net(tf.constant([[1, 5, 9]], tf.int64))   # "pieces" from truegain.ship.tokens.encode, padded with 0

Every step of the ONNX file is done by the TensorFlow step that means the same. Only the steps that our own files use
are here, and anything else is refused. The general converter onnx2tf 2.6.9 was tried first, but its results stop with
an error on real answers of other sizes. After converting, the scores of the whole exam are compared with those that
PyTorch wrote into the file, and nothing is saved if they differ.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import tensorflow as tf
from onnx import numpy_helper

from .exam import EXAM, questions, read_rows
from .gate import CLOSE
from .scorer import About
from .tokens import encode

END = 2**31 - 1
LARGE = 1_000  # numbers in a table that is weights, and not the size of something


def _slice(x: Any, starts: Any, ends: Any, axes: Any = None, steps: Any = None) -> Any:
    parts = [slice(None)] * len(x.shape)
    for i, axis in enumerate(range(len(starts)) if axes is None else axes):
        start, end = (int(v[i]) if abs(int(v[i])) < END else None for v in (starts, ends))  # huge means "to the end"
        parts[int(axis)] = slice(start, end, 1 if steps is None else int(steps[i]))
    return x[tuple(parts)]


def _normalise(x: Any, scale: Any, bias: Any, axis: int = -1, epsilon: float = 1e-5, **_: Any) -> Any:
    centre = x - tf.reduce_mean(x, axis, keepdims=True)
    return centre / tf.sqrt(tf.reduce_mean(centre**2, axis, keepdims=True) + epsilon) * scale + bias


def _reshape(x: Any, shape: Any, allowzero: int = 0) -> Any:
    """In ONNX, a 0 means "as it was"."""
    if isinstance(shape, np.ndarray) and (shape == 0).any() and not allowzero:
        shape = [tf.shape(x, tf.int64)[i] if n == 0 else n for i, n in enumerate(shape)]
    return tf.reshape(x, shape)


STEPS: dict[str, Callable[..., Any]] = {
    "Add": lambda a, b: a + b,
    "Cast": lambda x, to, **_: tf.cast(x, tf.as_dtype(onnx.helper.tensor_dtype_to_np_dtype(to))),
    "Concat": lambda *x, axis: tf.concat(x, axis),
    "Div": lambda a, b: a / b,
    "Equal": lambda a, b: tf.equal(a, b),
    "Erf": lambda x: tf.math.erf(x),
    "Expand": lambda x, shape: tf.broadcast_to(x, tf.broadcast_dynamic_shape(tf.shape(x, tf.int64), shape)),
    "Gather": lambda x, i, axis=0: tf.gather(x, i, axis=axis),
    "Gemm": lambda a, b, c, transB=0, **_: tf.matmul(a, b, transpose_b=bool(transB)) + c,
    "LayerNormalization": _normalise,
    "MatMul": lambda a, b: tf.matmul(a, b) if len(b.shape) == len(a.shape) else tf.tensordot(a, b, 1),
    "Mul": lambda a, b: a * b,
    "Range": lambda start, end, step: tf.range(start, end, step),
    "Reshape": _reshape,
    "Shape": lambda x, start=0, end=END: tf.shape(x, tf.int64)[start:end],
    "Slice": _slice,
    "Softmax": lambda x, axis=-1: tf.nn.softmax(x, axis),
    "Squeeze": lambda x, axes=None: tf.squeeze(x, None if axes is None else [int(a) for a in axes]),
    "Transpose": lambda x, perm: tf.transpose(x, perm),
    "Unsqueeze": lambda x, axes: tf.expand_dims(x, int(axes[0])),
    "Where": lambda test, a, b: tf.where(test, a, b),
}


class Defender(tf.Module):  # type: ignore[misc]
    """The large tables of weights are variables, so gradients reach them."""

    def __init__(self, file: Path) -> None:
        super().__init__(name="defender")
        graph = onnx.load(str(file)).graph
        self.values: dict[str, Any] = {}
        for table in graph.initializer:
            value = numpy_helper.to_array(table)
            name = table.name.replace(".", "_")
            large = value.size >= LARGE
            self.values[table.name] = tf.Variable(value.astype(np.float32), name=name) if large else value
        self.steps = []
        for node in graph.node:
            if node.op_type not in STEPS:
                raise SystemExit(f"This file uses {node.op_type}, which is not translated here.")
            options = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            self.steps.append((STEPS[node.op_type], tuple(node.input), node.output[0], options))

    @tf.function(input_signature=[tf.TensorSpec([None, None], tf.int64, "pieces")], autograph=False)  # type: ignore[untyped-decorator]
    def __call__(self, pieces: Any) -> Any:
        """How much each answer looks like a cheat."""
        now = dict(self.values) | {"pieces": pieces}
        for step, inputs, output, options in self.steps:
            now[output] = step(*(now[i] for i in inputs), **options)
        return tf.identity(now["score"], "score")


def convert(file: Path, out: Path, exam: Path = EXAM) -> float:
    """Returns the largest difference from PyTorch over the exam."""
    saved = {p.key: p.value for p in onnx.load(str(file)).metadata_props}
    about, model = About.from_text(saved), Defender(file)
    numbers = [encode(puzzle, answer) for puzzle, answer in questions(read_rows(exam))]
    scores: list[float] = []
    for at in range(0, len(numbers), 32):
        part = numbers[at : at + 32]
        table = tf.ragged.constant(part, tf.int64).to_tensor(0)
        scores += model(table).numpy().tolist()
    worst = float(np.abs(np.array(scores) - about.exam_scores).max())
    if not worst <= CLOSE[about.weights]:
        raise SystemExit(f"A score differs from PyTorch by {worst:.4f}, so nothing was saved.")
    tf.saved_model.save(model, str(out), signatures=model.__call__.get_concrete_function())
    return worst


if __name__ == "__main__":
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    print(f"Saved in {target}. The largest difference from PyTorch over the exam is {convert(source, target):.5f}.")
