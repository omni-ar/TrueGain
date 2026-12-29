# TrueGain

**Does your filter block good things more often while they are new? Drop in its log and find out, in your browser.**

**[Check your own filter](https://true-gain.vercel.app/check.html)** · [Watch the film](https://true-gain.vercel.app/)

![A fighter jet destroys an older one above the clouds: a scene from the project's film](web/public/posters/gen5.webp)

## The problem

Many fraud checks, spam filters and guards for AI models learn from the past. So they can block what is honest but new: a new customer, a new sender, a new skill. One overall false-alarm rate hides it.

TrueGain began with AI models that train themselves. They can learn to cheat their tests, so a detector is put in front. This project measures what such a detector does to right answers of a new kind, and turns the question into a tool for other filters.

## The tool

![The log check on real email: of the first ten good mails per sender, 2.4% were blocked for known senders and 5.8% for new ones](pictures/check.webp)

It needs a CSV file with one line for each decision: what kind it was, whether it was blocked, and whether it was good. It compares up to ten good cases of every new kind with up to ten of every known kind, says how sure it is, and lists what to look at first. The file never leaves the browser. In a terminal it needs only Python:

```bash
python -m truegain.check log.csv --kind device
```

**Tried on 5,952 real emails** with a simple spam filter. Of the first ten good mails per sender, it blocked 5.8% for new senders and 2.4% for known ones (gap 3.4 points, 95% interval 0.7 to 6.0). One new sender accounts for 76% of all good mail that was blocked.

## What the experiments found

| Question | Result |
|---|---|
| Does a cheat detector block new skills? | **Yes, on small models.** In the average run it blocked 35% of right answers to a new skill, and 0.1% on familiar work. The models ended at 46% of the new skill, against 88% with a perfect checker. |
| Does it happen in a real language model? | **In one of two.** MiniCPM5-1B learned the skill in 0 of 15 runs behind the detector. When as many right answers were blocked at random at each step, 10 of 15 did. Qwen2.5-Coder-0.5B did not confirm it. |
| How much harm can one mistake do? | **A lot, for one rare skill.** When one step's right answers were turned down once, 3 of 13 runs learned it. The same 13 runs without that mistake all did. |
| Does asking before blocking help? | **Yes, if the answers are good.** A few careful checks raised the small models from 46% to 66%, and MiniCPM5-1B from 0 to 4 of 10 runs. With 10% wrong checks, the small models were back at 49%. |
| Can a defence learn from frontier attackers? | **Partly.** In round five, 54% of cheats by Claude Opus 5.6 and GPT-6.3-Astra got past a network that learned from them, and 82% past its frozen copy. |

"Learned" means that more than 40% of new questions were answered correctly. For the ten repeat runs on MiniCPM5-1B, the test of one mistake and the contest, the rules were written first. The data behind every result is in `results/`.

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
- **A model's code is never trusted.** Answers run in a small Python subset with its own checker and a limit on how much work each may cause.
- **Two training engines.** PyTorch for graphics cards and JAX for TPUs. Tests check that both give the same scores and updates, up to rounding.
- **A busy sender does not drown the others.** Each kind counts with at most ten cases, and certainty comes from the number of kinds. On 2,400 made-up logs without a gap, the check raised 14 false alarms. The price: it missed about half of the real gaps of 15 points, mostly in logs with few kinds.

## Run it

```bash
pip install -e ".[dev]"                                  # Python 3.11 or later
python -m truegain.check web/public/logs/mail.csv --kind sender --time mail --since 2381
truegain toy                                             # the main experiment, about an hour on a 4 GB graphics card
cd web && npm install && npm run dev                     # the website
```

All 279 tests need every extra: `pip install -e ".[dev,real,tpu,ship]"`, then `pytest`.

## Limits, and what failed

- **It is a research prototype.** The training experiments use models of up to 1.1 billion weights and one-line programs. The harm in a language model rests on one model and one skill.
- **Our own method lost.** A detector that also learns from its checks came fourth of five on the language model.
- **Older models did not catch up easily.** On general Python tasks, 16 examples from a newer attacker brought three small guards 0 to 4 points, too little for the rule set beforehand. They did not help Claude Haiku 4.5.
- **The check cannot say why.** New kinds may differ in other ways too, and mistakes that nobody ever looked at stay invisible.
- **It is not the only way.** A library such as Fairlearn compares error rates between groups that you name. This tool finds what is new by itself and needs no code.

## Built with

PyTorch, JAX, LoRA, ONNX Runtime, FastAPI, Docker, GitHub Actions, TypeScript and three.js. The film is drawn in code, without downloaded models or footage.

`truegain/` holds the experiments and the check, `pilot/` the frontier contests and the mail test, `service/` the web service, `web/` the website, and `results/` the data.

[MIT licence](LICENSE). The typefaces Besley, Red Hat Mono and Routed Gothic keep their own, the SIL Open Font License.
