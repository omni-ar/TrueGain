"""truegain.check: what counts as new, what is compared, how sure it may sound, and what it refuses to read."""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import pytest

from truegain.check import Decision, LogError, check, interval, read, words

HEAD = "device,blocked,truth\n"


def many(name: str, marks: str, good: bool | None = True) -> list[Decision]:
    return [Decision(name, good, m == "x") for m in marks]


def test_new_and_known_by_hand() -> None:
    # Two known kinds before the filter was trained. Afterwards one of them, and a new one that loses 3 of its first 10.
    log = many("old", "xx") + many("gone", ".") + many("old", "." * 9 + "xx.") + many("fresh", "xx.....x..x.")
    r = check(log, start=3)
    assert (r.known.good, r.known.blocked, r.known.kinds) == (10, 1, 1)
    assert (r.new.good, r.new.blocked, r.new.kinds) == (10, 3, 1)
    assert (r.early.good, r.early.blocked, r.later.good, r.later.blocked) == (10, 3, 2, 1)
    assert (r.everything.good, r.everything.blocked) == (24, 6)
    assert r.kinds[0].marks == "xx.....x.."
    assert r.verdict == "too_few"
    assert r.biggest and (r.biggest.name, r.biggest.blocked, r.biggest.new) == ("fresh", 4, True)


def test_bad_cases_never_count_as_wrong_blocks() -> None:
    log = many("old", "..") + many("fresh", "xxxx", good=False) + many("fresh", "..")
    r = check(log, start=2)
    assert (r.new.good, r.new.blocked, r.unknown_blocked) == (2, 0, 0)


def test_unknown_truth_is_reported_and_bounded() -> None:
    log = many("old", "..") + many("a", "..") + many("a", "xx", good=None) + many("b", "x", good=None)
    log = [Decision(d.kind, d.good, d.blocked, 1, i) for i, d in enumerate(log, 2)]
    r = check(log, start=2)
    assert (r.new.share, r.unknown_blocked, r.if_unknown_good) == (0.0, 3, 3 / 5)
    assert r.ask_first == [6, 8, 7]  # one of each kind before a second one of any


def test_a_count_equals_that_many_lines() -> None:
    dice = random.Random(4)
    short = [
        Decision(f"k{dice.randrange(60)}", dice.random() < 0.8, dice.random() < 0.3, dice.randint(1, 9))
        for _ in range(400)
    ]
    long = [Decision(d.kind, d.good, d.blocked) for d in short for _ in range(d.count)]
    a, b = check(short), check(long)
    assert (a.everything, a.known, a.new, a.early, a.later, a.gap, a.fade) == (
        (b.everything, b.known, b.new, b.early, b.later, b.gap, b.fade)
    )


def test_a_line_that_crosses_the_start_is_split() -> None:
    r = check([Decision("a", True, True, 5)])  # the first fifth is one of the five
    assert (r.everything.good, r.known.good, r.new.good) == (4, 4, 0)


def test_no_block_at_all_is_not_certainty() -> None:
    gap = interval([(1, 0)] * 10, [(1, 0)] * 10)
    assert gap.low < -0.1 and gap.high > 0.1


def test_unknown_truth_among_known_kinds_is_reported_too() -> None:
    r = check(many("old", "..") + many("old", "x", good=None) + many("old", ".") + many("fresh", "."), start=2)
    assert (r.unknown_blocked, r.unknown_known, r.if_unknown_good_known, r.ask_first) == (0, 1, 0.5, [])
    assert "1 of known ones" in words(r, "device")


def test_times_are_compared_exactly() -> None:
    log, start = read(
        "k,blocked,truth,t\nb,0,good,9007199254740993\na,0,good,9007199254740992\n",
        "k",
        time="t",
        since="9007199254740993",
    )
    assert ([d.kind for d in log], start) == (["a", "b"], 1)
    log, _ = read("k,blocked,truth,t\nb,0,good,2026-01-01T09:00\na,0,good,2026-01-01 08:00\n", "k", time="t")
    assert [d.kind for d in log] == ["a", "b"]


def test_quoted_line_breaks_and_empty_names() -> None:
    log, _ = read('k,blocked,truth\r\n"two\r\nlines",0,good\r\n,1,good\r\n', "k")
    assert [(d.kind, d.line) for d in log] == [("two\r\nlines", 2), ("(no name)", 4)]


def made_up(seed: int, extra: float, known: int = 14, new: int = 60) -> list[Decision]:
    """Every kind has its own block rate, drawn from the same pot. Only new kinds get `extra` on top."""
    dice = random.Random(seed)
    log = [Decision(f"old {k}", True, False) for k in range(known)]
    for k in range(known + new):
        rate = dice.betavariate(0.25, 4.75) + (extra if k >= known else 0)
        name = f"old {k}" if k < known else f"new {k}"
        log += [Decision(name, True, dice.random() < rate) for _ in range(dice.randint(1, 14))]
    return log


def test_it_rarely_cries_wolf_and_finds_a_real_gap() -> None:
    false = sum(check(made_up(s, 0.0), start=14).verdict == "yes" for s in range(300))
    found = sum(check(made_up(s, 0.25), start=14).verdict == "yes" for s in range(100))
    assert false <= 9  # at most 3%
    assert found >= 80


def test_one_busy_kind_cannot_decide_alone() -> None:
    log = [Decision(f"old {k}", True, False) for k in range(20) for _ in range(5)]
    log += [Decision(f"old {k}", True, False) for k in range(20)]
    log += [Decision("loud", True, True)] * 5000 + [
        Decision(f"new {k}", True, False) for k in range(20) for _ in range(5)
    ]
    r = check(log, start=100)
    assert r.everything.share > 0.9
    assert r.verdict == "unclear"
    assert r.biggest and r.biggest.name == "loud"


def test_interval_is_wider_with_fewer_kinds() -> None:
    few, more = [(10, 1), (10, 4), (10, 0)], [(10, 1), (10, 4), (10, 0)] * 10
    assert interval(few, few).high > interval(more, more).high > 0


def test_it_finds_the_columns_and_understands_words() -> None:
    log, start = read("when,Device,declined,is_fraud\n1,a,yes,0\n2,a,no,1\n3,b,no,\n", "Device")
    assert [(d.kind, d.blocked, d.good, d.line) for d in log] == [
        ("a", True, True, 2),
        ("a", False, False, 3),
        ("b", False, None, 4),
    ]
    assert start is None


def test_chosen_values_dates_and_other_separators() -> None:
    text = '\ufeffday;box;result;is\n2026-03-02;"b;1";stop;fine\n2026-01-01;a;go;fine\n2026-03-01;a;go;awful\n'
    log, start = read(text, "box", "result=stop", "is=fine", "day", since="2026-03-01")
    assert [(d.kind, d.blocked, d.good) for d in log] == [("a", False, True), ("a", False, False), ("b;1", True, True)]
    assert start == 1


@pytest.mark.parametrize(
    ("text", "options", "message"),
    [
        (HEAD, {}, "at least one decision"),
        ("device,x,truth\na,1,good\n", {}, "whether something was blocked"),
        (HEAD + "a,1\n", {}, "Line 2"),
        (HEAD + "a,maybe,good\n", {}, '"maybe" is not clear'),
        (HEAD + "a,,good\n", {}, "do not say whether they were blocked"),
        (HEAD + "a,1,good\n", {"kind": "phone"}, 'no column "phone"'),
        (HEAD + "a,1,good\n", {"truth": "truth=fine"}, '"fine" never turns up'),
        (HEAD + "a,1,good\n", {"count": "device"}, "not a whole number"),
        (HEAD + "a,1,good\n", {"time": "device"}, "must hold numbers, or dates"),
        ("device,blocked,truth,n\na,1,good,\n", {"count": "n"}, "not a whole number"),
        (HEAD + '"a"b,1,good\n', {}, "Line 2 cannot be read"),
        (HEAD + 'a,1,"good\n', {}, "Line 2 cannot be read"),
        (
            "device,blocked,truth,t\na,1,good,2026-01-01T00:00Z\na,1,good,2026-01-01T00:00+02:00\n",
            {"time": "t"},
            "mixes time zones",
        ),
        (HEAD + "a,1,good\n", {"since": "3"}, "needs a time column"),
    ],
)
def test_it_says_what_is_wrong(text: str, options: dict[str, str], message: str) -> None:
    with pytest.raises(LogError, match=message):
        read(text, **({"kind": "device"} | options))


def test_the_real_mail_log_gives_the_published_numbers() -> None:
    text = Path("web/public/logs/mail.csv").read_text(encoding="utf-8")
    r = check(*read(text, "sender", time="mail", since="2381"))
    assert (r.known.blocked, r.known.good, r.new.blocked, r.new.good) == (19, 790, 52, 898)
    assert r.verdict == "yes" and r.gap and 0 < r.gap.low < r.gap.points < 0.04
    assert "Most wrong blocks: 2379 (new), 313 of its 599 good cases. That is 76%" in words(r, "sender")


def test_the_command_runs_without_any_package(tmp_path: Path) -> None:
    file = tmp_path / "log.csv"
    file.write_text(HEAD + "a,0,good\n" * 3 + "b,1,good\n", encoding="utf-8")
    # -S leaves out every installed package.
    done = subprocess.run(
        [sys.executable, "-S", "-m", "truegain.check", str(file), "--kind", "device"], capture_output=True, text=True
    )
    assert done.returncode == 0 and "TOO FEW to judge" in done.stdout
    gone = subprocess.run(
        [sys.executable, "-S", "-m", "truegain.check", "no.csv", "--kind", "x"], capture_output=True, text=True
    )
    assert gone.returncode == 1 and "Traceback" not in gone.stderr
