"""Is honest mail blocked more often while its sender is new? A plain spam filter on real mail, then truegain.check.

    python -m pilot.mail FOLDER          FOLDER holds the five .tar.bz2 files of the SpamAssassin public corpus:
                                         spamassassin.apache.org/old/publiccorpus (2002 and 2003)

Fixed before the first look at any result: the oldest 40% of the mail trains a naive Bayes filter on the words of
subject and text. It never sees the sender, and it never learns again. Its cut blocks 2% of honest training mail, in
five folds. All later mail is judged. The published log holds no text and no address, only a number for each sender.
"""

from __future__ import annotations

import csv
import email
import email.policy
import email.utils
import json
import math
import re
import sys
import tarfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from email.message import Message
from pathlib import Path

from truegain.check import Decision, check, words

TRAIN, CUT, FOLDS = 0.4, 0.02, 5
LOG, RESULT = Path("web/public/logs/mail.csv"), Path("results/mail.json")


@dataclass(frozen=True)
class Mail:
    when: datetime
    sender: str
    good: bool
    text: str
    words: frozenset[str]


def arrival(m: Message) -> datetime | None:
    """When the last server took it in. Spam often lies in its Date line, so that is only the fallback."""
    for text in [str(r).rpartition(";")[2] for r in m.get_all("Received", [])[:1]] + [str(m.get("Date", ""))]:
        try:
            when = email.utils.parsedate_to_datetime(text.strip())
        except (ValueError, TypeError, IndexError, OverflowError):
            continue
        when = when.replace(tzinfo=UTC) if when.tzinfo is None else when.astimezone(UTC)
        if 2001 <= when.year <= 2003:
            return when
    return None


def body(m: Message) -> str:
    parts = []
    for part in m.walk():
        if part.get_content_maintype() == "text":
            raw = part.get_payload(decode=True)
            parts.append(raw.decode("latin-1") if isinstance(raw, bytes) else "")
    return " ".join(parts)


def load(folder: Path) -> list[Mail]:
    out = []
    for file in sorted(folder.glob("*.tar.bz2")):
        with tarfile.open(file) as box:
            for member in box:
                data = box.extractfile(member) if member.isfile() and "cmds" not in member.name else None
                if data is None:
                    continue
                m = email.message_from_bytes(data.read(), policy=email.policy.compat32)
                sender = email.utils.parseaddr(str(m.get("From", "")))[1].lower()
                text = f"{m.get('Subject', '')} {body(m)}".lower()
                when = arrival(m)
                if when is None or not sender:
                    continue
                out.append(Mail(when, sender, "ham" in file.name, text, frozenset(re.findall(r"[a-z$!']{3,20}", text))))
    out.sort(key=lambda m: m.when)
    once: dict[tuple[str, str], Mail] = {}
    for m in out:
        once.setdefault((m.sender, m.text), m)  # of equal mails, only the first to arrive
    return list(once.values())


class Filter:
    """Naive Bayes on which words turn up. Above zero means more like spam."""

    def __init__(self, mail: Sequence[Mail]):
        self.count = {g: Counter(w for m in mail if m.good is g for w in m.words) for g in (True, False)}
        self.mails = {g: sum(m.good is g for m in mail) for g in (True, False)}

    def score(self, m: Mail) -> float:
        def weight(w: str) -> float:
            spam, ham = ((self.count[g][w] + 1) / (self.mails[g] + 2) for g in (False, True))
            return math.log(spam / ham)

        return math.log(self.mails[False] / self.mails[True]) + sum(weight(w) for w in sorted(m.words))


def main(folder: Path) -> None:
    mail = load(folder)
    split = int(TRAIN * len(mail))
    past = mail[:split]
    for name, part in (("training", past), ("later", mail[split:])):
        span = f"{part[0].when:%Y-%m-%d} to {part[-1].when:%Y-%m-%d}"
        print(name, len(part), "mails,", sum(m.good for m in part), "honest,", span)
    if "--dates" in sys.argv:
        return
    held_out = [0.0] * split
    for f in range(FOLDS):
        fold = Filter([m for i, m in enumerate(past) if i % FOLDS != f])
        for i in range(f, split, FOLDS):
            held_out[i] = fold.score(past[i])
    honest = sorted((s for s, m in zip(held_out, past, strict=True) if m.good), reverse=True)
    cut = honest[int(CUT * len(honest))]
    final = Filter(past)
    scores = held_out + [final.score(m) for m in mail[split:]]
    number = {s: i for i, s in enumerate(dict.fromkeys(m.sender for m in mail), 1)}
    log = [
        Decision(f"sender {number[m.sender]}", m.good, s > cut, 1, i)
        for i, (m, s) in enumerate(zip(mail, scores, strict=True), 2)
    ]
    report = check(log, split)
    caught = [d.blocked for d in log[split:] if not d.good]
    print(f"spam caught later: {sum(caught)} of {len(caught)}\n")
    print(words(report, "sender"))
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["mail", "sender", "blocked", "truth"])
        w.writerows([i, d.kind.split()[1], int(d.blocked), "good" if d.good else "spam"] for i, d in enumerate(log, 1))
    saved = asdict(report) | {"since": split + 1, "spam_caught": sum(caught), "spam": len(caught)}
    RESULT.write_text(json.dumps({k: v for k, v in saved.items() if k != "kinds"}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
