"""Does a new kind of honest network traffic get blocked more than familiar traffic, and does asking about flags help?

    python pilot/network.py effect DATA OUT.jsonl --seed 0 --pairs dns/Exploits,http/Fuzzers
    python pilot/network.py stream DATA OUT.jsonl --seed 0 --pairs dns/Exploits --model net --reviews 40

DATA is a folder with `train.parquet` and `test.parquet` of UNSW-NB15. A pair names a service that is absent from
training (new honest traffic) and an attack category that is absent from training (a new attack).
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from threadpoolctl import threadpool_limits

Array = np.ndarray[Any, Any]
SERVICES = ("-", "dns", "http", "smtp", "ftp", "ftp-data", "ssh", "pop3", "dhcp", "snmp", "ssl", "irc", "radius")
PROTOCOLS, STATES = ("tcp", "udp", "arp", "ospf"), ("FIN", "CON", "INT", "REQ", "RST")
# stcpb and dtcpb are random sequence numbers.
NOT_NUMBERS = ("attack_cat", "label", "service", "proto", "state", "stcpb", "dtcpb")
FALSE_ALARMS = 0.05
# Method: which answers get a review, and whether the detector learns from them.
METHODS: dict[str, tuple[str, bool]] = {
    "frozen": ("", False),
    "frozen, flags reviewed": ("flags at random", False),
    "learns from flags": ("flags at random", True),
    "learns from the riskiest flags": ("riskiest flags", True),
    "learns from random reviews": ("random", True),
    "learns from uncertain ones": ("uncertain", True),
    "learns from ones near the threshold": ("near the threshold", True),
    "isolation forest": ("", False),
    "both kinds in training": ("", False),
}
Score = Callable[[Array], Array]


def scale(rows: Array) -> QuantileTransformer:
    return QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0).fit(rows)


def load(folder: Path) -> tuple[Array, Array, Array, Array]:
    """Features, attack or not, attack category and service. Rows that appear with both labels are dropped."""
    d = pd.concat([pd.read_parquet(folder / f"{part}.parquet") for part in ("train", "test")])
    for c in ("attack_cat", "service", "proto", "state"):
        d[c] = d[c].astype(str)
    features = [c for c in d.columns if c not in ("attack_cat", "label")]
    ambiguous = d.groupby(features, observed=True)["label"].transform("nunique") > 1
    d = d[~ambiguous].drop_duplicates(features).reset_index(drop=True)
    x = [d[[c for c in d.columns if c not in NOT_NUMBERS]].to_numpy(np.float32)]
    for column, values in (("service", SERVICES), ("proto", PROTOCOLS), ("state", STATES)):
        x += [(d[column] == v).to_numpy(np.float32)[:, None] for v in values]
    return np.concatenate(x, 1), d.label.to_numpy(int), d.attack_cat.to_numpy(str), d.service.to_numpy(str)


def split(y: Array, category: Array, service: Array, attack: str, honest: str, seed: int) -> dict[str, Array]:
    """Rows that never overlap. The new service is absent from training for attacks as well as for honest traffic,
    so the detector cannot learn that the service itself means attack."""
    dice = np.random.default_rng(seed)
    kinds = {
        "familiar": (y == 0) & (service != honest),
        "new": (y == 0) & (service == honest),
        "known_attack": (y == 1) & (category != attack) & (service != honest),
        "new_attack": (y == 1) & (category == attack) & (service != honest),
        "hidden_attack": (y == 1) & (service == honest),
    }
    sizes = {
        "familiar": {"train": 12000, "threshold": 4000, "stream": 7800, "fresh": 4000},
        "new": {"stream": 1000, "fresh": 600, "reference": 600},
        "known_attack": {"train": 6000, "stream": 500, "fresh": 800},
        "new_attack": {"stream": 500, "fresh": 600, "reference": 600},
        "hidden_attack": {"stream": 200, "fresh": 300, "reference": 300},
    }
    out: dict[str, Array] = {}
    for kind, mask in kinds.items():
        rows, at = dice.permutation(np.flatnonzero(mask)), 0
        for use, n in sizes[kind].items():
            out[f"{kind}/{use}"] = rows[at : at + n]
            at += n
    return out


def pick(rule: str, p: Array, cut: float, how_many: int, dice: np.random.Generator) -> Array:
    """Which rows a person looks at."""
    flags = np.flatnonzero(p > cut)
    if rule == "flags at random":
        return dice.permutation(flags)[:how_many]
    if rule == "riskiest flags":
        out: Array = flags[np.argsort(-p[flags], kind="stable")][:how_many]
        return out
    if rule == "random":
        return dice.permutation(len(p))[:how_many]
    if rule in ("uncertain", "near the threshold"):
        middle = 0.5 if rule == "uncertain" else cut
        return np.argsort(np.abs(p - middle), kind="stable")[:how_many]
    return np.array([], int)


def risk_of(model: Any, x: Array) -> Score:
    if isinstance(model, IsolationForest):
        return lambda rows: -model.score_samples(x[rows])
    return lambda rows: model.predict_proba(x[rows])[:, 1]


def effect(data: tuple[Array, Array, Array, Array], honest: str, attack: str, seed: int) -> list[dict[str, Any]]:
    """Share of each kind blocked, by five sorts of detector, with the new kinds kept out of training or put in."""
    x, y, category, service = data
    s = split(y, category, service, attack, honest, seed)
    unused = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=0)
    models: dict[str, Callable[[], Any]] = {
        "boosting": lambda: HistGradientBoostingClassifier(max_iter=80, random_state=seed, early_stopping=False),
        "forest": lambda: RandomForestClassifier(100, min_samples_leaf=2, n_jobs=1, random_state=seed),
        "logistic": lambda: make_pipeline(unused, LogisticRegression(max_iter=300)),
        "net": lambda: make_pipeline(unused, MLPClassifier((64, 32), max_iter=15, random_state=seed)),
        "isolation forest": lambda: IsolationForest(n_estimators=200, n_jobs=1, random_state=seed),
    }
    out = []
    for name, make in models.items():
        for included in (False, True):
            more = [s[f"{k}/stream"] for k in ("new", "new_attack", "hidden_attack")] if included else []
            rows, model = np.concatenate([s["familiar/train"], s["known_attack/train"], *more]), make()
            honest_only = name == "isolation forest"  # it learns what is normal, and never sees an attack
            fitted = model.fit(x[rows[y[rows] == 0]]) if honest_only else model.fit(x[rows], y[rows])
            p = risk_of(fitted, x)
            cut = np.quantile(p(s["familiar/threshold"]), 1 - FALSE_ALARMS)
            kinds = ("familiar", "new", "known_attack", "new_attack", "hidden_attack")
            blocked = {k: float((p(s[f"{k}/fresh"]) > cut).mean()) for k in kinds if len(s[f"{k}/fresh"])}
            out.append(
                {"seed": seed, "honest": honest, "attack": attack, "model": name, "included": included} | blocked
            )
    return out


def stream(
    data: tuple[Array, Array, Array, Array],
    honest: str,
    attack: str,
    seed: int,
    kind: str,
    reviews: int,
    weight: int = 50,
    wrong: float = 0.0,
    rare: bool = False,
) -> list[dict[str, Any]]:
    """Five batches of 2,000 flows. Each method decides on a batch before it learns from it.

    A review shows the true label: honest traffic is let through and an attack is stopped. After each batch the
    learning methods are fitted again on their training rows and everything reviewed so far.
    """
    x, y, category, service = data
    s = split(y, category, service, attack, honest, seed)
    sizes = {"familiar": 1560, "new": 200, "known_attack": 100, "new_attack": 100, "hidden_attack": 40}
    if rare:  # everything new, and every attack, ten times rarer. This needs more familiar rows.
        sizes = {"familiar": 1956, "new": 20, "known_attack": 10, "new_attack": 10, "hidden_attack": 4}
        familiar = np.random.default_rng(seed).permutation(np.flatnonzero((y == 0) & (service != honest)))
        s["familiar/stream"] = familiar[27800:37580]
    base = np.concatenate([s["familiar/train"], s["known_attack/train"]])
    if kind == "net":
        x = scale(x[base]).transform(x).astype(np.float32)
    mix, batches = np.random.default_rng(1000 + seed), []
    for b in range(5):
        parts = {k: s[f"{k}/stream"][b * n : (b + 1) * n] for k, n in sizes.items()}
        rows = np.concatenate(list(parts.values()))
        names = np.concatenate([[k] * len(v) for k, v in parts.items()])
        order = mix.permutation(len(rows))
        batches.append((rows[order], names[order]))

    def with_cut(p: Score) -> tuple[Score, float]:
        return p, float(np.quantile(p(s["familiar/threshold"]), 1 - FALSE_ALARMS))

    def fitted(rows: Sequence[int], truth: Sequence[int], times: int) -> tuple[Score, float]:
        """Every reviewed row counts several times, because there are so few of them."""
        i = np.concatenate([base, np.repeat(np.array(rows, int), times)])
        labels = np.concatenate([y[base], np.repeat(np.array(truth, int), times)])
        model: Any = MLPClassifier((64, 32), max_iter=12, batch_size=256, random_state=seed)
        if kind == "boosting":
            model = HistGradientBoostingClassifier(max_iter=80, random_state=seed, early_stopping=False)
        model.fit(x[i], labels)
        return with_cut(risk_of(model, x))

    alone = IsolationForest(n_estimators=200, n_jobs=1, random_state=seed).fit(x[s["familiar/train"]])
    everything = np.concatenate([s[f"{k}/reference"] for k in ("new", "new_attack", "hidden_attack")])
    first = {
        "isolation forest": with_cut(risk_of(alone, x)),
        "both kinds in training": fitted(everything, y[everything], 1),
    }
    frozen, out = fitted([], [], 1), []
    for method, (rule, learns) in METHODS.items():
        p, cut = first.get(method, frozen)
        dice = np.random.default_rng(seed)
        seen: list[int] = []
        truths: list[int] = []
        stopped, total = dict.fromkeys(sizes, 0), dict.fromkeys(sizes, 0)
        for rows, names in batches:
            risk = p(rows)
            stop, looked = risk > cut, pick(rule, risk, cut, reviews, dice)
            truth = y[rows[looked]].copy()
            mistakes = dice.random(len(looked)) < wrong
            truth[mistakes] = 1 - truth[mistakes]
            stop[looked] = truth == 1
            for k in sizes:
                stopped[k] += int(stop[names == k].sum())
                total[k] += int((names == k).sum())
            seen += list(rows[looked])
            truths += list(truth)
            if learns:
                p, cut = fitted(seen, truths, weight)
        row = {"seed": seed, "honest": honest, "attack": attack, "model": kind, "method": method}
        row |= {"reviews": len(seen), "rare": rare, "wrong": wrong}
        for k in sizes:
            row[f"stream_{k}"] = stopped[k] / total[k] if total[k] else None
            fresh = s[f"{k}/fresh"]
            row[f"fresh_{k}"] = float((p(fresh) > cut).mean()) if len(fresh) else None
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("effect", "stream"))
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pairs", required=True, help="service/attack, separated by commas")
    parser.add_argument("--model", choices=("boosting", "net"), default="boosting")
    parser.add_argument("--reviews", type=int, default=40, help="reviews per batch of 2,000")
    parser.add_argument("--wrong", type=float, default=0.0, help="share of reviews that are mistaken")
    parser.add_argument("--rare", action="store_true")
    a = parser.parse_args()
    warnings.filterwarnings("ignore")
    data = load(a.data)
    with threadpool_limits(1):
        for pair in a.pairs.split(","):
            honest, attack = pair.split("/")
            if a.part == "effect":
                rows = effect(data, honest, attack, a.seed)
            else:
                rows = stream(data, honest, attack, a.seed, a.model, a.reviews, wrong=a.wrong, rare=a.rare)
            with a.out.open("a") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            print(pair, "done", flush=True)


if __name__ == "__main__":
    main()
