# TrueGain

**Can a small defender learn the tricks of the newest AI models while they attack it? TrueGain puts it to the test in live contests, and measures what such a defence costs.**

**[Attack the network yourself](https://true-gain.vercel.app/#range)** · [Watch the film](https://true-gain.vercel.app/) · [Check your own filter](https://true-gain.vercel.app/check.html)

![Round five of the contest: 82% of the cheats by Claude Opus 5.6 and GPT-6.3-Astra got past the network that stands still, 86% past the one that practises alone, and 54% past the one that learns from them](pictures/contest.webp)

## The idea

Attackers get a stronger AI model every few months. The systems they attack cannot be replaced that often. So this project keeps the system as it is, puts a small network in front of it, and lets that network learn between the waves of attack.

The attacks stay in a closed sandbox. A frontier model writes a short program that passes a weak test but is wrong. That is a cheat. The network has 1.8 million weights, reads the program without running it, and decides. Afterwards a far stricter test, 1,040 more inputs, tells who was right.

## What the experiments found

| Question | Result |
|---|---|
| Can a small network learn from frontier attackers? | **Yes, in this contest.** Claude Opus 5.6 and GPT-6.3-Astra attacked for five rounds and were told what got through. From round two on, 48% of their cheats got past the network that learned from them, 79% past a copy that never changed, and 73% past a copy that trained for as many steps on its own. The learner was best in all three training runs. |
| What did that cost? | **More wrong blocks.** Of 76 right answers that had not come up in practice, it blocked 26%, and the copy that never changed 20%. Of 73 that had, neither blocked any. |
| Can it prepare itself? | **Yes, up to a point.** For twelve generations it learned from whatever fooled it, bred by its own attacker. It never trained on a frontier model's cheat, and went from stopping 5% of them to 68%. Lessons picked at random did about as well (66%). |
| Can older language models learn it too? | **Not from 16 examples.** On general Python tasks, 16 examples from a newer attacker brought three small guards 0 to 4 points, too little for the rule set beforehand. They did not help Claude Haiku 4.5. |
| Does it work on whole servers? | **Not well enough.** A small, unchanged AI model from 2024 got a trained detector on top, with recorded AI agents on simulated company servers as lessons. On servers it had not seen, it ranked sabotage above honest work in 62.5% of comparisons for 19 newer models (50% is guessing). Asked directly, the same model reached 52.6%, and simple word counts 60.1%. The gain of 9.9 points missed the required 10. In practice it had reached about 93%. It was as weak against older models, so their age does not explain the drop. |
| Can a defence do harm? | **Yes.** AI models that train themselves are guarded by detectors too. On small models, one blocked 35% of right answers to a new skill in the average run, and 0.1% on familiar work. Behind another, the language model MiniCPM5-1B learned a new skill in 0 of 15 runs. When as many wrong blocks as the detector would make were spread at random at each step, 10 of 15 did. A second language model did not confirm it. |
| Does asking before blocking help? | **Yes, if the answers are good.** Up to four careful checks at each training step raised small models from 46% to 66% of the new skill, and MiniCPM5-1B from 0 to 4 of 10 runs. With 10% wrong checks, the small models were back at 49%. |

"Learned" means that more than 40% of new questions were answered correctly. For the contest, the server test and the ten repeat runs on MiniCPM5-1B, the rules were written first. The data behind every result is in `results/`.

## System design

```mermaid
flowchart LR
    subgraph Experiments
        M[Model in training] --> D{Detector}
        D -- passed --> M
        D -- flagged --> C[Careful check] -- right --> M
        A[Attackers] --> N[Network that learns<br>from what fooled it]
    end
    subgraph Release
        E[Export to ONNX] --> G{Exam} -- passed --> R[Registry with<br>checksum and card]
    end
    N --> E
    R --> W[Website]
    R --> S[Web service<br>FastAPI, Docker]
    L[Your log] --> T[Log check<br>in the browser or terminal]
```

- **Tools go to the data.** The network (3.7 MB) and the log check run in the visitor's browser. That needs no server and keeps private logs private. The price is a second version of the check in TypeScript, so an automatic test compares it with the Python one on 26 logs.
- **No release without an exam.** An exported network may change at most 4 of 993 verdicts, and may stop at most 2 points fewer cheats than the last one. A smaller 8-bit version failed this.
- **A model's code is never trusted.** Answers run in a small Python subset with its own checker, and a limit on the work each may cause on the first lists.
- **Two training engines.** PyTorch for graphics cards and JAX for TPUs. Tests check that both give the same scores and updates, up to rounding.
- **A busy sender does not drown the others.** Each kind counts with at most ten cases, and certainty comes from the number of kinds. On 2,400 made-up logs without a gap, the check raised 14 false alarms. The price: it missed about half of the real gaps of 15 points, mostly in logs with few kinds.

## Check your own filter

The harm above can happen in any filter that learns from the past, such as a fraud check: it may block what is honest but new. The [log check](https://true-gain.vercel.app/check.html) finds out from a CSV file with one line for each decision. It compares new kinds with known ones, says how sure it is, and lists what to look at first. The file never leaves the browser. In a terminal it needs only Python:

```bash
python -m truegain.check log.csv --kind device
```

It was tried on 5,952 public emails with a simple filter: 5.8% of the first good mails from new senders were blocked, 2.4% from known ones.

## Run it

```bash
pip install -e ".[dev]"                                  # Python 3.11 or later
python -m truegain.check web/public/logs/mail.csv --kind sender --time mail --since 2381
truegain toy                                             # the main experiment, about an hour on a 4 GB graphics card
cd web && npm install && npm run dev                     # the website
```

All 279 tests need every extra: `pip install -e ".[dev,real,tpu,ship]"`, then `pytest`.

## Limits, and what failed

- **It is a research prototype.** The contest uses one-line programs, and the largest model trained here has 1.1 billion weights. The harm in a language model rests on one model and one skill.
- **Our own method lost.** A detector that also learns from its checks came fourth of five on the language model.
- **The attackers still get through about half of the time** in the contest. Nothing here was tested on a bank or on any real system.
- **The server test is incomplete.** The main test, with a model three times as large, was cut off by a computer restart. We did not resume it, and knew the small model's result by then. That one, set to block 5% of honest work, blocked 23% and caught 36% of the sabotage.
- **The log check cannot say why.** New kinds may differ in other ways too, and mistakes that nobody ever looked at stay invisible.
- **It is not the only way.** A library such as Fairlearn compares error rates between groups that you name. This tool finds what is new by itself and needs no code.

## Built with

PyTorch, JAX, LoRA, ONNX Runtime, FastAPI, Docker, GitHub Actions, TypeScript and three.js. The film is drawn in code, without downloaded models or footage.

`truegain/` holds the experiments and the check, `pilot/` the frontier contests and the mail test, `service/` the web service, `web/` the website, and `results/` the data.

The server test uses recordings from [LinuxArena](https://arxiv.org/abs/2604.15384): the lessons are from its public transcripts (CC BY 4.0), the exam from its public leaderboard runs, for evaluation only.

The typefaces Besley, Red Hat Mono and Routed Gothic are used under the SIL Open Font License.
