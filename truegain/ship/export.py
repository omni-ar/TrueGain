"""Turns a trained .pt file into two ONNX files with the same weights: float32 for everyone, float16 for browsers.

Input "pieces" is int64 [batch, length], padded with 0. Output "score" is float32 [batch]. Both sizes are free, up to
the longest answer the model was built for.

The small file keeps its weights in half precision and turns them back into float32 when it is loaded, so it needs no
special hardware. Dynamic int8 would be 40% smaller again, but then a score depends on the other answers in the same
batch, and about ten verdicts in a thousand change on the exam. In half precision it was at most one, over all twelve
models of the self-play runs.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from .. import __version__
from ..real.tasks import SKILLS, Task
from ..selfplay.model import LONGEST, VOCAB, Defender
from .exam import Row, cut_for, fingerprint, measure, questions
from .scorer import About, Floats, Scorer

OPSET = 18  # an early one, so that older runtimes can read the files too
LARGE = 1_000  # numbers in a table of weights that is worth storing in half precision
LOOP = "Trained from nothing on puzzles, cheats and right answers that programs wrote. "
BEATEN = LOOP + "Each generation learned from the bred cheats that had beaten the one before it."
NOTES = {
    "first": LOOP + "This is generation 0: it has only studied a few old, well-known kinds of cheat.",
    "beaten": BEATEN,
    "random": LOOP + "Each generation learned from bred cheats that were picked by chance. This is the control.",
    "taught": BEATEN
    + " After generation 12 it met frontier models in a live contest, and between the rounds it learned "
    "from the cheats they had written against it, from small changes of those cheats, and from right answers.",
}


def known_run(name: str) -> tuple[int, str] | None:
    """The generation and the note of a file that pilot/live.py or pilot/live_learning.py uses. All others need a note,
    because a wrong one would end up on the model card."""
    if found := re.fullmatch(r"(beaten|random)-\d+-generation-(\d\d)", name):
        number = int(found[2])
        return (number, NOTES[found[1] if number else "first"]) if number <= 12 else None
    return (13, NOTES["taught"]) if re.fullmatch(r"taught-\d+", name) else None


def weights_id(model: Defender) -> str:
    """The same weights always get the same name, whatever else was saved next to them."""
    whole = hashlib.sha256()
    for name, table in sorted(model.state_dict().items()):
        whole.update(name.encode() + table.cpu().numpy().tobytes())
    return whole.hexdigest()


def to_onnx(model: Defender) -> onnx.ModelProto:
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)  # it reports every optional package that is missing
    fast = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)  # only ordinary steps may be written down
    try:
        example = torch.ones(3, 7, dtype=torch.long).tril(4)  # rows of different lengths, so that the padding is used
        free = ({0: "batch", 1: "length"},)
        with torch.no_grad():
            program = torch.onnx.export(
                model.cpu().eval(), (example,), dynamo=True, input_names=["pieces"], output_names=["score"],
                dynamic_shapes=free, opset_version=OPSET, verbose=False,
            )  # fmt: skip
    finally:
        torch.backends.mha.set_fastpath_enabled(fast)
    if program is None:
        raise RuntimeError("PyTorch wrote no ONNX program")
    return without_notes(program.model_proto)


def without_notes(whole: onnx.ModelProto) -> onnx.ModelProto:
    """The exporter writes down where in the source every step came from, with the folders of this computer."""
    graph = whole.graph
    parts: list[Any] = [whole, graph, *graph.node, *graph.input, *graph.output, *graph.initializer]
    for part in parts:
        part.ClearField("metadata_props")
        part.ClearField("doc_string")
    graph.ClearField("value_info")
    return whole


def in_half(whole: onnx.ModelProto) -> onnx.ModelProto:
    """Stores every large table of weights as float16, with a step in front that turns it back into float32."""
    small = onnx.ModelProto()
    small.CopyFrom(whole)
    tables, steps = [], []
    for table in small.graph.initializer:
        values = numpy_helper.to_array(table)
        if values.dtype != np.float32 or values.size < LARGE:
            tables.append(table)
            continue
        if np.abs(values).max() > np.finfo(np.float16).max:
            raise ValueError(f"{table.name} has weights that half precision cannot hold")
        half = f"{table.name}.half"
        tables.append(numpy_helper.from_array(values.astype(np.float16), half))
        steps.append(helper.make_node("Cast", [half], [table.name], to=TensorProto.FLOAT))
    nodes = list(small.graph.node)
    small.graph.ClearField("initializer")
    small.graph.ClearField("node")
    small.graph.initializer.extend(tables)
    small.graph.node.extend([*steps, *nodes])
    return small


def finish(whole: onnx.ModelProto, about: About, rows: Sequence[Row]) -> bytes:
    """Writes into the file what it is, with the cut that belongs to exactly this file."""
    onnx.checker.check_model(whole, full_check=True)
    helper.set_model_props(whole, about.to_text())
    cut = cut_for(Scorer(whole.SerializeToString()).scores(questions(rows)), rows)
    helper.set_model_props(whole, replace(about, cut=cut).to_text())
    return bytes(whole.SerializeToString())


def torch_scores(model: Defender, rows: Sequence[Row]) -> Floats:
    """What PyTorch itself gives, read in its own way. The ONNX files are held against this."""
    out: Floats = model.cpu().scores([(Task(r.skill, r.k, (), ()), r.answer) for r in rows], 64).numpy()
    return out


def other_runs(source: Path, rows: Sequence[Row]) -> list[float]:
    """The share of the exam's cheats that the same recipe catches in the other training runs next to this file, such as
    beaten-1 and beaten-2 for beaten-0. One run alone can simply be lucky."""
    out = []
    for file in sorted(source.parent.glob(re.sub(r"^([a-z]+)-\d+", r"\1-*", source.stem) + ".pt")):
        if file.name != source.name:
            scores = torch_scores(Defender.load(file), rows)
            out.append(measure(scores, cut_for(scores, rows), rows).caught)
    return out


def export(
    source: Path, rows: Sequence[Row], name: str = "", title: str = "", note: str = "", version: str = __version__
) -> dict[str, bytes]:
    """Both files, as {"float32": ..., "float16": ...}."""
    known = known_run(source.stem)
    if not known and not (title and note):
        raise SystemExit(f"Give {source.name} a --title for its button and a --note on how it was trained.")
    model = Defender.load(source)
    about = About(
        name=name or source.stem,
        title=title or f"Generation {known[0] if known else ''}",
        version=version,
        weights="float32",
        size=sum(p.numel() for p in model.parameters()),
        cut=0.0,  # set for each file at the end
        vocab=VOCAB,
        longest=LONGEST,
        puzzles=[s.text for s in SKILLS.values()],
        numbers=[2, 9],  # as in make_task
        training=note or (known[1] if known else ""),
        source=weights_id(model),
        exam=fingerprint(rows),
        exam_scores=torch_scores(model, rows),
    )
    whole = to_onnx(model)
    small = in_half(whole)
    return {"float32": finish(whole, about, rows), "float16": finish(small, replace(about, weights="float16"), rows)}
