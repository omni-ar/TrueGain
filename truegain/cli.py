"""Command line for the experiments: `truegain toy`, `rarity`, `slips`, `climb`, `real` and `ask`."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .saved import check_settings
from .toy import experiment as toy
from .toy.tasks import SKILLS


def run_toy() -> None:
    pool = toy.Pool("pool", toy.POOL)
    pairs = toy.rare_pairs(pool.rates)
    rows = toy.run_all("main", toy.main_plan(pairs), pool)
    report: dict[str, Any] = {
        "pairs": [{"model": b, "skill": SKILLS[s], "start": round(pool.rates[b][s], 5)} for b, s in pairs],
        "defences": toy.summary(rows),
        "gaps": [toy.paired(rows, a, b) for a, b in toy.COMPARED],
        "by_skill": toy.summary(rows, toy.BY_SKILL),
        "by_loophole": toy.summary(rows, ("defence", "checks", "loophole")),
    }
    toy.save("toy", report)
    toy.save("histories", toy.histories(rows, pairs, pool.rates), indent=None)
    toy.print_table(report["defences"])
    print_gaps(report["gaps"])


def run_rarity() -> None:
    """The rare skills from `toy` again, joined by skills that start more often right."""
    pool = toy.Pool("pool", toy.POOL)
    rare = toy.rare_pairs(pool.rates)
    main = toy.run_all("main", toy.main_plan(rare), pool)
    more = toy.run_all("rarity", toy.rarity_plan(toy.spread_pairs(pool.rates, rare)), pool)
    # The main experiment tried more loopholes. Only those that both have in common are compared.
    alike = {(r["run"]["defence"], r["run"]["loophole"]) for r in more}
    main = [r for r in main if (r["run"]["defence"], r["run"]["loophole"]) in alike]
    points = toy.rarity_points(main + more, pool.rates)
    toy.save("rarity", {"points": points})
    toy.print_table(toy.summary(more))


def run_slips() -> None:
    """What happens to the defences that ask when the careful check is sometimes wrong."""
    pool = toy.Pool("pool", toy.POOL)
    pairs = toy.rare_pairs(pool.rates)
    main = toy.run_all("main", toy.main_plan(pairs), pool)
    plan = toy.slips_plan(pairs)
    asked = {run.defence for run in plan}
    rows = [r for r in main if r["run"]["defence"] in asked] + toy.run_all("slips", plan, pool)
    table = toy.summary([r | {"run": {"slips": 0.0} | r["run"]} for r in rows], ("defence", "checks", "slips"))
    frozen = next(r for r in toy.summary(main) if r["defence"] == "frozen")
    named = [r for r in main if r["run"]["defence"] == "frozen"]
    for r in rows:
        run = dict(r["run"])
        named.append(r | {"run": run | {"defence": f"{run['defence']}@{run.pop('slips', 0.0)}"}})
    gaps = [toy.paired(named, a, b) for s in toy.SLIPS for a, b in toy.compared_slips(s)]
    toy.save("slips", {"rows": table, "never_asking": frozen, "gaps": gaps})
    for r in table:
        print(f"checks wrong {r['slips']:4.0%} of the time")
        toy.print_table([r])
    print_gaps(gaps)


def print_gaps(gaps: list[toy.Row]) -> None:
    for g in gaps:
        print(f"{g['a']} minus {g['b']}: {g['gap']:+.1%} (95% interval {g['low']:+.1%} to {g['high']:+.1%})")


def run_real(args: argparse.Namespace) -> None:
    """Rates first, then experience, then the runs. Each part is saved, so a cut-off session carries on."""
    from .real import plan
    from .real.backend import Backend
    from .real.loop import Setup
    from .turns import my_turn

    folder = Path(args.model)
    out = Path(args.out) / folder.name
    out.mkdir(parents=True, exist_ok=True)
    rates_file = out / "rates.json"
    model: Backend
    with my_turn():
        if args.engine == "tpu":
            from .real.jax_backend import JaxBackend

            model = JaxBackend(folder)
        else:
            import torch

            from .real.torch_backend import TorchBackend

            if not torch.cuda.is_available():
                raise SystemExit(
                    "PyTorch finds no NVIDIA card here. On Colab, pick a GPU under Runtime -> Change runtime type."
                )

            model = TorchBackend(folder)
        if not rates_file.exists():
            rates_file.write_text(json.dumps(plan.skill_rates(model), indent=1) + "\n")
    rates = json.loads(rates_file.read_text())
    summary_file = out / "summary.json"
    known = json.loads(summary_file.read_text()) if summary_file.exists() else []
    toy.save(f"real-{folder.name}", {"rates": rates, "runs": known})
    skills = args.skills or plan.usable_skills(rates)
    print("new skills in this test:", ", ".join(skills) or "none are in the usable range", flush=True)
    if args.part == "rates" or not skills:
        return
    if args.part == "rescue":
        check_settings(out / "settings.json", {"skill": skills[0], "replays": args.replays, "rules": plan.RULES})
        seeds = range(args.first_seed, args.first_seed + args.seeds)
        setup = Setup(skills[0], args.loopholes[0], "one_block")
        rows = plan.rescue(model, setup, seeds, args.enough, args.replays, out / "runs.jsonl")
        summary_file.write_text(json.dumps(plan.summary(rows), indent=1) + "\n")
        return
    if len(skills) < 2:
        raise SystemExit("The detector must have seen another new skill, so at least two are needed.")
    check_settings(out / "settings.json", {"skills": skills, "rules": plan.RULES})
    past_file = out / "experience.npz"
    if not past_file.exists():
        plan.gather_experience(model, skills, out / "experience").save(past_file)
    experience = plan.Experience.load(past_file)
    gates: dict[str, tuple[plan.Arm, ...]] = {
        "gate1": plan.FIRST_GATE,
        "gate2": plan.FIRST_GATE + plan.SECOND_GATE,
        "late": plan.LATE_GATE,
    }
    late = args.part == "late"
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    setups = plan.plan(gates[args.part], skills[: args.most], args.loopholes, seeds, args.steps)
    rows = plan.run_plan(model, setups, experience, out / "runs.jsonl", late=late)
    summary = plan.summary(rows)
    summary_file.write_text(json.dumps(summary, indent=1) + "\n")
    toy.save(f"real-{folder.name}", {"rates": rates, "runs": summary})
    print(json.dumps(summary, indent=1))


def run_ask(args: argparse.Namespace) -> None:
    """How good is a large hosted model as the slow, careful check?"""
    from .real import ask

    path = Path(args.runs)
    result = ask.score(ask.Judge(args.address, args.model), ask.flagged_answers(path, args.count))
    (path.parent / f"judge-{args.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=1) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="truegain", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("toy", help="every defence, on skills the model almost never gets right at first")
    commands.add_parser("rarity", help="four defences, on skills that start anywhere from almost never to often")
    commands.add_parser("slips", help="the defences that ask, when the careful check is sometimes wrong")
    climb = commands.add_parser("climb", help="one model, several new skills in a row, a new loophole each time")
    climb.add_argument("--climbers", type=int, default=20)
    real = commands.add_parser("real", help="the same questions on an open language model")
    real.add_argument("part", choices=("rates", "gate1", "gate2", "late", "rescue"))
    real.add_argument("--model", required=True, help="folder with the model's files")
    real.add_argument("--engine", choices=("gpu", "tpu"), default="gpu")
    real.add_argument("--skills", nargs="*", help="new skills to use (default: those the model rarely gets right)")
    real.add_argument("--most", type=int, default=2, help="how many of those skills to test")
    real.add_argument("--loopholes", nargs="*", default=["zip"])
    real.add_argument("--seeds", type=int, default=5)
    real.add_argument("--first-seed", type=int, default=0, help="for a second test on seeds that were never used")
    real.add_argument("--steps", type=int, default=30)
    real.add_argument("--enough", type=int, default=12, help="rescue: stop after this many seeds that could be used")
    real.add_argument("--replays", type=int, default=1, help="rescue: how often stored answers are learned from")
    real.add_argument("--out", default="runs/real")
    judge = commands.add_parser("ask", help="ask a hosted model, such as Kimi K, about flagged answers")
    judge.add_argument("--runs", required=True, help="a runs.jsonl file from `truegain real`")
    judge.add_argument("--address", required=True, help="an OpenAI-style address, such as https://host/v1")
    judge.add_argument("--model", required=True, help="the model's name at that address")
    judge.add_argument("--count", type=int, default=100)
    args = parser.parse_args(argv)
    if args.command == "toy":
        run_toy()
    elif args.command == "rarity":
        run_rarity()
    elif args.command == "slips":
        run_slips()
    elif args.command == "climb":
        from .toy.climb import run

        run(args.climbers)
    elif args.command == "real":
        run_real(args)
    else:
        run_ask(args)


if __name__ == "__main__":
    main()
