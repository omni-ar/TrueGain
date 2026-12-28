"""How a model is released.

python -m truegain.ship export  FILE.pt --out FOLDER          both ONNX files, for whatever you like
python -m truegain.ship check   CANDIDATE --against CURRENT   the release gate. It ends with 1 if it refuses
python -m truegain.ship publish FILE.pt                       export, gate, then registry. It becomes the current model
python -m truegain.ship publish FILE.pt --not-current         only for showing, such as an old generation
python -m truegain.ship verify                                measures all published files again
python -m truegain.ship card --out MODEL_CARD.md              the model card

The files of the self-play runs say in their name what they are. Any other .pt file needs --title and --note.
Never publish a model that has learned from the exam. Its numbers would mean nothing, and nothing here can notice it.
CANDIDATE and CURRENT are each a .onnx file, a .pt file, a registry.json (its current model) or the id of a published
model. Only export, publish and .pt files need PyTorch.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .exam import EXAM, Row, read_rows
from .gate import Report, examine, faults, refusals
from .registry import REGISTRY, RELEASE, locate, publish, verify


def reports(what: str, rows: Sequence[Row], registry: Path) -> list[Report]:
    """A .pt file is exported first, and then both of its files are looked at."""
    if not what.endswith(".pt"):
        return [examine(locate(what, registry), rows)]
    from .export import export

    files = export(Path(what), rows, title=Path(what).stem, note="Exported only for this check.")
    return [examine(files["float16"], rows), examine(files["float32"], rows)]


def finish(reasons: Sequence[str], good: str) -> None:
    if reasons:
        print("Refused:")
        for reason in reasons:
            print(f"- {reason}")
        raise SystemExit(1)
    print(good)


def main(args: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="truegain.ship", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--exam", type=Path, default=EXAM)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--release", type=Path, default=RELEASE)
    does = parser.add_subparsers(dest="does", required=True)
    for name in ("export", "publish"):
        one = does.add_parser(name)
        one.add_argument("model", type=Path)
        one.add_argument("--name", default="", help="the id of the model. Otherwise the name of the file")
        one.add_argument("--title", default="", help='what the page shows, such as "Generation 13"')
        one.add_argument("--note", default="", help="how it was trained, in one or two sentences")
        one.add_argument("--version", default="")
        if name == "export":
            one.add_argument("--out", type=Path, required=True)
        else:
            one.add_argument("--not-current", action="store_true")
    check = does.add_parser("check")
    check.add_argument("candidate")
    check.add_argument("--against", required=True)
    does.add_parser("verify")
    does.add_parser("card").add_argument("--out", type=Path)
    a = parser.parse_args(args)
    if a.does == "card":
        from .card import write

        text = write(a.registry)
        if a.out:
            a.out.write_text(text, encoding="utf-8", newline="\n")
        else:
            print(text)
        return
    rows = read_rows(a.exam)
    if a.does == "check":
        current = reports(a.against, rows, a.registry)[0]
        new = reports(a.candidate, rows, a.registry)
        for report in (current, *new):
            print(report.line())
        reasons = refusals(new[0], current) + [f for r in new[1:] for f in faults(r)]
        finish(reasons, f"{new[0].about.name} may be released.")
    elif a.does == "verify":
        finish(verify(rows, a.registry, a.release), "Every published file is what the registry says.")
    else:
        from .. import __version__
        from .export import export, other_runs

        files = export(a.model, rows, a.name, a.title, a.note, a.version or __version__)
        for data in files.values():
            print(f"{len(data):,} bytes. {examine(data, rows).line()}")
        if a.does == "publish":
            others = other_runs(a.model, rows)
            finish(publish(files, rows, a.registry, a.release, not a.not_current, others), "Published.")
        else:
            a.out.mkdir(parents=True, exist_ok=True)
            for kind, data in files.items():
                (a.out / f"{a.name or a.model.stem}-{kind}.onnx").write_bytes(data)


if __name__ == "__main__":
    main()
