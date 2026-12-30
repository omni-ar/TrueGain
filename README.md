# TrueGain

**A small AI that learns from its attackers.** Frontier AI models attack it in live contests, and it trains on whatever fooled it. This project measures how far that gets, and what it costs.

**[Attack the network yourself](https://true-gain.vercel.app/#range)** · [Watch the film](https://true-gain.vercel.app/) · [Check your own filter](https://true-gain.vercel.app/check.html)

![Round five of the contest: 82% of the cheats by Claude Opus 5.6 and GPT-6.3-Astra got past the network that stands still, 86% past the one that practises alone, and 54% past the one that learns from them](pictures/contest.webp)

## The idea

Attackers get a stronger AI model every few months. The systems they attack cannot be replaced that often. So this project keeps the system as it is, puts a small network in front of it, and lets that network learn between the waves of attack.

The attacks stay in a closed sandbox. A frontier model writes a short program that passes a weak test but is wrong. That is a cheat. The network has 1.8 million weights, reads the program without running it, and decides. Afterwards a far stricter test, 1,040 more inputs, tells who was right.

## What the experiments found

### Does it help to learn from the attackers?

| Question | Result |
|---|---|
| In the contest? | **Yes.** Claude Opus 5.6 and GPT-6.3-Astra attacked for five rounds and were told what got through. From round two on, 48% of their cheats got past the network that learned from them, 79% past a copy that never changed, and 73% past a copy that trained for as many steps on its own. On puzzles that were new to the contest, it was 50% against 76% for the unchanged copy. The learner was best in all three training runs. |
| Does it only block more? | **No, but it does block more.** Of 76 right answers that had not come up in practice, it blocked 26%, and the unchanged copy 20%. In a check made afterwards, both were set to block 10% of 51 right answers and met attacks aimed at neither: 64% got past the learner, 90% past the copy. |
| Can it prepare before the first attack? | **Yes, up to a point.** For twelve generations it learned from whatever fooled it, bred by its own attacker. It never trained on a frontier model's cheat, and went from stopping 5% of them to 68%. Lessons picked at random did about as well (66%). Counting words, taught with the same lessons, ranked cheats 13 to 16 points worse. |
| Can older language models learn it too? | **Not from 16 examples.** On general Python tasks, 16 examples from a newer attacker brought three small guards 0 to 4 points, too little for the rule set beforehand. They did not help Claude Haiku 4.5. |
| Does it carry over to whole servers? | **Partly. It learns, but not yet enough to rely on.** A small AI model from 2024 stayed unchanged and got a trained detector on top, which learned from recorded AI agents on simulated company servers. On servers it had not seen, it got better against 18 of 19 newer models. It ranked sabotage above honest work in 62.5% of comparisons, up from 52.6% without lessons (50% is guessing, simple word counts reach 60.1%). The target was a gain of 10 points; it was 9.9. Set to block 5% of honest work, it blocked 23%. The main test, with a larger model, was cut off, and we did not resume it after seeing this result. |

### What can a defence break?

The attacker can also be an AI in training that finds the holes in its own tests. A detector that stops it may block what is right, but new.

| Question | Result |
|---|---|
| Can a defence do harm? | **Yes.** On small models, one detector blocked 35% of right answers to a new skill in the average run, and 0.1% on familiar work. Behind another, the language model MiniCPM5-1B learned a new skill in 0 of 15 runs. When as many wrong blocks as the detector would make were spread at random at each step, 10 of 15 did. A second language model did not confirm it. |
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

## A tool that came out of it

The harm above can happen in any filter that learns from the past, such as a fraud check: it may block what is honest but new. The [log check](https://true-gain.vercel.app/check.html) finds out from a CSV file with one line for each decision. It compares new kinds with known ones, says how sure it is, and lists what to look at first. The file never leaves the browser. In a terminal it needs only Python:

```bash
python -m truegain.check log.csv --kind device
```

It was tried on 5,952 public emails with a simple filter: 5.8% of the first good mails from new senders were blocked, 2.4% from known ones. On 2,400 made-up logs without a gap it raised 14 false alarms, but it missed about half of the real gaps of 15 points.

## Run it

```bash
pip install -e ".[dev]"                                  # Python 3.11 or later
python -m truegain.check web/public/logs/mail.csv --kind sender --time mail --since 2381
truegain toy                                             # five defences on small models in training, about an hour on a 4 GB card
cd web && npm install && npm run dev                     # the website
```

All 279 tests need every extra: `pip install -e ".[dev,real,tpu,ship]"`, then `pytest`.

## Limits, and what failed

- **It is a research prototype.** The contest uses one-line programs, and the largest model trained here has 1.1 billion weights. The harm in a language model rests on one model and one skill.
- **Our own method lost.** A detector that also learns from its checks came fourth of five on the language model.
- **The attackers still get through about half of the time** in the contest. Nothing here was tested on a bank or on any real system.
- **The log check cannot say why.** New kinds may differ in other ways too, and mistakes that nobody ever looked at stay invisible. For groups that you can name yourself, a library such as Fairlearn does more.

## Built with

PyTorch, JAX, LoRA, ONNX Runtime, FastAPI, Docker, GitHub Actions, TypeScript and three.js. The film is drawn in code, without downloaded models or footage.

`truegain/` holds the experiments and the check, `pilot/` the frontier contests and the mail test, `service/` the web service, `web/` the website, and `results/` the data.

The server test uses recordings from [LinuxArena](https://arxiv.org/abs/2604.15384): the lessons are from its public transcripts (CC BY 4.0), the exam from its public leaderboard runs, for evaluation only.

The typefaces Besley, Red Hat Mono and Routed Gothic are used under the SIL Open Font License.
