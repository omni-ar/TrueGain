"""Does your filter block good things more often while they are new? It reads a log of decisions and needs only Python.

    python -m truegain.check log.csv --kind device
    python -m truegain.check log.csv --kind device --blocked decision=declined --truth label=legit \\
        --time date --since 2026-03-01

The log is a CSV file with a header and one line for each decision, oldest first or with a `--time` column:

    kind      what may be new: a device, a product, a country, a sender, a skill
    blocked   whether the filter blocked it
    truth     whether it was good, as known later. Empty or "unknown" where nobody knows
    count     optional: how many equal decisions the line stands for

A kind is new if it first turned up after `--since`, the day the filter was last trained. Without that day, the first
fifth of the log tells which kinds are known. The first ten good cases of every new kind are compared with ten good
cases of every known kind from the same period. How sure the answer is depends on how many kinds there are, not on how
many cases, because cases of the same kind stand or fall together.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

FIRST = 10  # good cases of each kind that are looked at
WARM_UP = 0.2  # without --since, this part of the log only tells which kinds are known
NEW_KINDS, KNOWN_KINDS = 10, 10  # with fewer kinds there is no verdict, only numbers

YES = {"1", "true", "yes", "y", "t"}
NO = {"0", "false", "no", "n", "f"}
UNKNOWN = {"", "unknown", "?", "na", "n/a", "nan", "none", "null", "pending"}
BLOCKED = {
    "blocked",
    "block",
    "declined",
    "decline",
    "rejected",
    "reject",
    "flagged",
    "denied",
    "deny",
    "removed",
    "spam",
}
PASSED = {"allowed", "allow", "approved", "approve", "accepted", "accept", "passed", "pass", "ok", "kept", "inbox"}
GOOD = {"good", "honest", "legit", "legitimate", "genuine", "right", "correct", "ham", "ok", "normal", "clean"}
BAD = {"bad", "fraud", "fraudulent", "spam", "cheat", "wrong", "abuse", "attack", "fake", "malicious"}
BLOCKED_NAMES = ("blocked", "is_blocked", "flagged", "declined", "rejected", "decision", "action", "verdict")
GOOD_NAMES = ("good", "honest", "legit", "genuine", "right", "correct", "is_good", "is_legit")
BAD_NAMES = ("bad", "fraud", "is_fraud", "spam", "is_spam", "cheat", "abuse", "chargeback")
TRUTH_NAMES = ("truth", "label", "class", "outcome")


class LogError(ValueError):
    """The log cannot be read as asked. The message says what to change."""


@dataclass(frozen=True)
class Decision:
    kind: str
    good: bool | None  # None: nobody knows
    blocked: bool
    count: int = 1
    line: int = 0


@dataclass(frozen=True)
class Share:
    """Good cases, how many of them were blocked, and how many kinds they belong to."""

    good: int
    blocked: int
    kinds: int

    @property
    def share(self) -> float:
        return self.blocked / self.good if self.good else 0.0


@dataclass(frozen=True)
class Gap:
    points: float
    low: float
    high: float


@dataclass(frozen=True)
class Kind:
    name: str
    line: int  # where it first turned up
    marks: str  # its first good cases in order: x blocked, . let through


@dataclass(frozen=True)
class Source:
    name: str
    good: int
    blocked: int
    new: bool


@dataclass
class Report:
    decisions: int
    everything: Share  # all good cases after the warm-up: the number most reports show
    known: Share
    new: Share
    early: Share  # new kinds that went on: their first ten good cases ...
    later: Share  # ... and their next ten
    gap: Gap | None
    fade: Gap | None
    verdict: str  # yes, unclear or too_few
    unknown_blocked: int  # blocked cases of new kinds whose truth nobody knows
    if_unknown_good: float  # the share for new kinds if all of those had been good
    unknown_known: int  # the same two for the known kinds
    if_unknown_good_known: float
    biggest: Source | None = None  # the kind with the most good cases blocked, over the whole period
    kinds: list[Kind] = field(default_factory=list)
    ask_first: list[int] = field(default_factory=list)  # lines worth a careful look


def interval(a: Sequence[tuple[int, int]], b: Sequence[tuple[int, int]]) -> Gap:
    """Share of a minus share of b, each a list of (good, blocked) per kind. Kinds are the independent units.

    A few kinds without a single block look more certain than they are. So each side is taken to be at least as uneven
    as all kinds together, and all together at least as uneven as with one blocked case.
    """

    def unevenness(part: Sequence[tuple[int, int]]) -> float:
        share = sum(x for _, x in part) / sum(n for n, _ in part)
        return len(part) / (len(part) - 1) * sum((x - share * n) ** 2 for n, x in part) / sum(n * n for n, _ in part)

    both = max(unevenness([*a, *b]), 1 / sum(n * n for n, _ in [*a, *b]))
    spread = sum(
        max(both, unevenness(part)) * sum(n * n for n, _ in part) / sum(n for n, _ in part) ** 2 for part in (a, b)
    )
    shares = [sum(x for _, x in part) / sum(n for n, _ in part) for part in (a, b)]
    return around(shares[0] - shares[1], spread, min(len(a), len(b)) - 1)


def around(middle: float, spread: float, free: int) -> Gap:
    z = 1.959964  # widened to Student's t for few kinds
    t = z + (z**3 + z) / (4 * free) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * free**2)
    reach = t * spread**0.5
    return Gap(middle, middle - reach, middle + reach)


def total(parts: Iterable[tuple[int, int]]) -> Share:
    parts = [p for p in parts if p[0]]
    return Share(sum(n for n, _ in parts), sum(x for _, x in parts), len(parts))


def check(log: Sequence[Decision], start: float | None = None, first: int = FIRST) -> Report:
    """`start` is how many decisions come before the filter was last trained."""
    if start is None:
        start = WARM_UP * sum(d.count for d in log)
    start = math.ceil(start)
    position, seen_at, line_of = 0, dict[str, int](), dict[str, int]()
    cases: dict[str, list[tuple[bool, int]]] = {}  # each kind's good cases after the warm-up: (blocked, count)
    maybe: dict[str, list[tuple[bool, int]]] = {}  # the same, with every blocked unknown counted as good
    unknown, ask = {True: 0, False: 0}, dict[str, list[int]]()
    for d in log:
        if d.kind not in seen_at:
            seen_at[d.kind], line_of[d.kind] = position, d.line
        after = position + d.count - max(position, start)  # a line that stands for many may lie on both sides
        if after > 0:
            if d.good:
                cases.setdefault(d.kind, []).append((d.blocked, after))
            if d.good or (d.good is None and d.blocked):
                maybe.setdefault(d.kind, []).append((d.blocked, after))
            if d.good is None and d.blocked:
                is_new = seen_at[d.kind] >= start
                unknown[is_new] += after
                if is_new:
                    ask.setdefault(d.kind, []).append(d.line)
        position += d.count

    def window(kind: str, skip: int, source: dict[str, list[tuple[bool, int]]]) -> tuple[int, int]:
        """(good, blocked) among the good cases number skip + 1 to skip + first of a kind."""
        at = good = stopped = 0
        for was_blocked, count in source.get(kind, []):
            inside = max(0, min(at + count, skip + first) - max(at, skip))
            good, stopped, at = good + inside, stopped + inside * was_blocked, at + count
        return good, stopped

    new = [k for k in seen_at if seen_at[k] >= start]
    known = [k for k in seen_at if seen_at[k] < start]
    new_parts = [p for k in new if (p := window(k, 0, cases))[0]]
    known_parts = [p for k in known if (p := window(k, 0, cases))[0]]
    went_on = [k for k in new if window(k, first, cases)[0]]
    pairs = [(window(k, 0, cases), window(k, first, cases)) for k in went_on]
    gap = interval(new_parts, known_parts) if len(new_parts) > 1 and len(known_parts) > 1 else None
    enough = len(new_parts) >= NEW_KINDS and len(known_parts) >= KNOWN_KINDS
    fade = None
    if len(pairs) >= NEW_KINDS:
        drops = [a[1] / a[0] - b[1] / b[0] for a, b in pairs]
        middle = sum(drops) / len(drops)
        spread = sum((x - middle) ** 2 for x in drops) / (len(drops) - 1) / len(drops)
        fade = around(middle, spread, len(drops) - 1)
    everything = {k: (sum(n for _, n in c), sum(n for b, n in c if b)) for k, c in cases.items()}
    worst = max(everything, key=lambda k: everything[k][1], default=None)
    order = sorted((k for k in new if k in cases), key=lambda k: (-window(k, 0, cases)[1], seen_at[k]))
    turns = max((len(v) for v in ask.values()), default=0)
    return Report(
        decisions=position,
        everything=total(everything.values()),
        known=total(known_parts),
        new=total(new_parts),
        early=total(a for a, _ in pairs),
        later=total(b for _, b in pairs),
        gap=gap,
        fade=fade,
        verdict="too_few" if gap is None or not enough else "yes" if gap.low > 0 else "unclear",
        unknown_blocked=unknown[True],
        if_unknown_good=total(window(k, 0, maybe) for k in new).share,
        unknown_known=unknown[False],
        if_unknown_good_known=total(window(k, 0, maybe) for k in known).share,
        biggest=None
        if worst is None or not everything[worst][1]
        else Source(worst, *everything[worst], seen_at[worst] >= start),
        kinds=[Kind(k, line_of[k], "".join(("x" if b else ".") * n for b, n in cases[k])[:first]) for k in order],
        # One of every kind before a second one of any: the first answer about a new kind teaches the most.
        ask_first=[v[i] for i in range(turns) for v in ask.values() if i < len(v)][:20],
    )


def split_choice(choice: str) -> tuple[str, str | None]:
    name, _, value = choice.partition("=")
    return name.strip(), value.strip().lower() if value else None


def find(header: Sequence[str], names: Sequence[str], what: str) -> str:
    by_name = {h.strip().lower(): h for h in header}
    for n in names:
        if n in by_name:
            return by_name[n]
    raise LogError(f"Which column says {what}? The file has: {', '.join(header)}.")


def meaning(
    values: Iterable[str], yes: set[str], no: set[str], chosen: str | None, what: str
) -> dict[str, bool | None]:
    """What each value in a column means. A chosen value means yes, and then every other known value means no."""
    out: dict[str, bool | None] = {}
    for raw in values:
        v = raw.strip().lower()
        if v in UNKNOWN and v != chosen:
            out[raw] = None
        elif chosen is not None:
            out[raw] = v == chosen
        elif v in yes or v in no:
            out[raw] = v in yes
        else:
            raise LogError(f'"{raw}" is not clear. Say which value means {what}, as in COLUMN=VALUE.')
    if chosen is not None and True not in out.values():
        raise LogError(f'"{chosen}" never turns up in that column.')
    return out


def read(
    text: str, kind: str, blocked: str = "", truth: str = "", time: str = "", count: str = "", since: str = ""
) -> tuple[list[Decision], float | None]:
    """The decisions, oldest first, and how many of them came before `since`."""
    text = text.removeprefix("\ufeff")
    top = text.split("\n", 1)[0]
    lines = csv.reader(io.StringIO(text, newline=""), delimiter=max(",;\t", key=top.count), strict=True)
    rows, begins = [], 1
    try:
        for r in lines:
            rows.append((begins, r))  # the line where it begins: quoted text may hold line breaks
            begins = lines.line_num + 1
    except csv.Error as e:
        raise LogError(f"Line {begins} cannot be read: {e}.") from None
    header = [h.strip() for h in rows[0][1]] if rows else []
    body = [(i, r) for i, r in rows[1:] if any(x.strip() for x in r)]
    if not body:
        raise LogError("The file needs a header and at least one decision.")
    if bad := next((i for i, r in body if len(r) != len(header)), None):
        raise LogError(f"Line {bad} does not have as many columns as the header.")

    def column(name: str) -> list[str]:
        if name not in header:
            raise LogError(f'There is no column "{name}". The file has: {", ".join(header)}.')
        at = header.index(name)
        return [r[at] for _, r in body]

    blocked_name, blocked_value = split_choice(blocked)
    truth_name, truth_value = split_choice(truth)
    blocked_name = blocked_name or find(header, BLOCKED_NAMES, "whether something was blocked")
    truth_name = truth_name or find(header, TRUTH_NAMES + GOOD_NAMES + BAD_NAMES, "whether something was good")
    upside_down = truth_name.lower() in BAD_NAMES  # in a column named "fraud", 1 means bad
    stopped = column(blocked_name)
    means = meaning(dict.fromkeys(stopped), YES | BLOCKED, NO | PASSED, blocked_value, "blocked")
    if None in means.values():
        raise LogError(f'Some lines do not say whether they were blocked (column "{blocked_name}").')
    was = column(truth_name)
    yes, no = (NO | GOOD, YES | BAD) if upside_down else (YES | GOOD, NO | BAD)
    good = meaning(dict.fromkeys(was), yes, no, truth_value, "good")
    kinds, counts = column(kind), column(count) if count else ["1"] * len(body)
    wrong = next((c for c in counts if not re.fullmatch(r"[1-9][0-9]{0,11}", c.strip())), None)
    if wrong is not None:
        raise LogError(f'"{wrong}" in the column "{count}" is not a whole number of 1 or more.')
    out = [
        Decision(k.strip() or "(no name)", good[g], bool(means[b]), int(c), i)
        for (i, _), k, g, b, c in zip(body, kinds, was, stopped, counts, strict=True)
    ]
    if not time:
        if since:
            raise LogError("A day to start from needs a time column.")
        return out, None
    when = moments([*column(time), *([since] if since else [])], time)
    order = sorted(range(len(out)), key=when.__getitem__)
    before = float(sum(d.count for d, w in zip(out, when, strict=False) if w < when[-1])) if since else None
    return [out[i] for i in order], before


def moments(values: Sequence[str], name: str) -> list[tuple[Fraction, str]]:
    """Something that sorts by time, for numbers or for dates written year first."""
    when = [v.strip() for v in values]
    if all(re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", w) for w in when):
        return [(Fraction(w), "") for w in when]
    if not all(re.match(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", w) for w in when):
        raise LogError(f'The column "{name}" must hold numbers, or dates such as 2026-12-29.')
    zones = {z[0] if (z := re.search(r"(Z|[+-][0-9]{2}:?[0-9]{2})$", w[10:])) else "" for w in when if len(w) > 10}
    if len(zones) > 1:
        raise LogError(f'The column "{name}" mixes time zones. Write all times in one of them.')
    return [(Fraction(0), w.replace("T", " ")) for w in when]


def words(r: Report, kind: str) -> str:
    def line(name: str, s: Share) -> str:
        return f"{name:44}{s.good:>9,}{s.kinds:>8,}{f'{s.share:.1%}' if s.good else '-':>10}"

    out = [
        f"{'':44}{'good':>9}{kind[:7]:>8}{'blocked':>10}",
        line("All good cases, one overall rate", r.everything),
        line(f"Already known: up to {FIRST} good cases each", r.known),
        line(f"New: their first {FIRST} good cases", r.new),
    ]
    if r.later.good:
        out.append(line(f"  those that went on: first {FIRST}", r.early))
        out.append(line(f"  the same ones, their next {FIRST}", r.later))
    out.append("")
    if r.gap:
        span = f"{100 * r.gap.points:+.1f} points (95% interval {100 * r.gap.low:+.1f} to {100 * r.gap.high:+.1f})"
    if r.verdict == "yes" and r.gap:
        out.append(f"YES. Good cases are blocked more often while their {kind} is new: {span}.")
        if r.fade is None:
            out.append("Too few of them went on long enough to say whether it fades.")
        elif r.fade.low > 0:
            out.append("It fades: the same ones are blocked less in their next good cases.")
        else:
            out.append("No clear sign that it fades with more cases.")
        out.append("A log cannot show why: new ones may differ from known ones in other ways too.")
    elif r.verdict == "unclear" and r.gap:
        out.append(f"NO CLEAR SIGN that being new matters: {span}.")
    else:
        out.append(
            f"TOO FEW to judge. It takes {NEW_KINDS} new and {KNOWN_KINDS} known ones with good cases; "
            f"this log has {r.new.kinds} and {r.known.kinds}."
        )
    if r.biggest:
        b = r.biggest
        out.append(
            f"Most wrong blocks: {b.name} ({'new' if b.new else 'known'}), {b.blocked:,} of its {b.good:,} good cases. "
            f"That is {b.blocked / r.everything.blocked:.0%} of all wrong blocks."
        )
    if r.unknown_blocked or r.unknown_known:
        out.append(
            f"Nobody knows the truth of {r.unknown_blocked:,} blocked cases of new ones "
            f"and {r.unknown_known:,} of known ones. "
            f"If all were good, the shares would be {r.if_unknown_good:.1%} and {r.if_unknown_good_known:.1%}. "
            "Checking them can change the answer."
        )
    if r.ask_first:
        out.append(f"Look at these lines first: {', '.join(map(str, r.ask_first))}")
    if hit := [k for k in r.kinds if "x" in k.marks][:10]:
        out += ["", f"New ones hit hardest (their first {FIRST} good cases, x = blocked):"]
        out += [f"  {k.marks:<{FIRST}}  {k.name}  (from line {k.line})" for k in hit]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m truegain.check", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("log", help="a CSV file with a header")
    parser.add_argument("--kind", required=True, help="the column that says what may be new")
    parser.add_argument("--blocked", default="", help="COLUMN, or COLUMN=VALUE where VALUE means blocked")
    parser.add_argument("--truth", default="", help="COLUMN, or COLUMN=VALUE where VALUE means good")
    parser.add_argument("--time", default="", help="a column to sort by. Otherwise the file must be oldest first")
    parser.add_argument("--since", default="", help="when the filter was last trained, written as in the time column")
    parser.add_argument("--count", default="", help="a column that says how many decisions a line stands for")
    parser.add_argument("--json", action="store_true", help="print everything as JSON")
    a = parser.parse_args(argv)
    try:
        text = Path(a.log).read_bytes().decode("utf-8")
        report = check(*read(text, a.kind, a.blocked, a.truth, a.time, a.count, a.since))
    except (LogError, OSError, UnicodeDecodeError) as e:
        raise SystemExit(f"{a.log}: {e}") from None
    print(json.dumps(asdict(report), indent=1) if a.json else words(report, a.kind))


if __name__ == "__main__":
    main()
