"""python -m truegain.selfplay --out runs/selfplay --exam results/frontier-attacks.json"""

import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path


def main() -> None:
    from .exam import read_exams  # not at the top: the helpers that breed programs would all load PyTorch
    from .league import Plan, breeding, first_lessons, lessons_so_far, play, quiet_right, table
    from .programs import some_tasks
    from .simple import rival

    parser = argparse.ArgumentParser(prog="truegain.selfplay")
    parser.add_argument("--out", type=Path, default=Path("runs/selfplay"))
    parser.add_argument("--exam", type=Path, default=Path("results/frontier-attacks.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--helpers", type=int, default=3)
    parser.add_argument("--rival-reads", type=int, default=20_000, help="lessons that fit in memory for the rival")
    for f in fields(Plan):
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default)
    args = parser.parse_args()
    plan = Plan(**{f.name: getattr(args, f.name) for f in fields(Plan)})
    folder, exams = args.out / f"{plan.lessons}-{plan.seed}", read_exams(args.exam)
    with ProcessPoolExecutor(args.helpers) as pool:
        rows = play(plan, folder, exams, breeding(pool), args.device)
        right = quiet_right(breeding(pool))
    studied = first_lessons(some_tasks(plan.tasks, 7_000 + plan.seed), plan.seed) + lessons_so_far(folder)
    studied = random.Random(0).sample(studied, min(args.rival_reads, len(studied)))
    simple = rival(studied, right, exams)
    out = {"plan": asdict(plan), "generations": rows, "table": table(folder, args.device)}
    out["rival"] = {"lessons": len(studied), "exams": simple}
    (args.out / f"{folder.name}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{folder.name} is done. The simple rival, with {len(studied)} of the same lessons: {simple}")


if __name__ == "__main__":
    main()
