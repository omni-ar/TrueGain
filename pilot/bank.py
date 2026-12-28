"""Do new kinds of honest bank customers get blocked more, and does asking about flags help?

    python pilot/bank.py DATA.parquet OUT.jsonl --seed 0 --segment device_os=windows --model net

DATA is Bank Account Fraud (Feedzai, NeurIPS 2022): invented applications, generated from a real bank's. It does not say
which kind of fraud each case is, so only the half about new honest customers can be tested. The segment is absent
from training, fraud and honest applications alike.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from network import FALSE_ALARMS, METHODS, Array, Score, pick, risk_of, scale
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

BATCHES, FAMILIAR, NEW = 5, 3600, 400


def load(path: Path, segment: str, seed: int) -> tuple[Array, Array, dict[str, Array]]:
    """Features, fraud or not, and which rows are used for what. Familiar rows come first."""
    dice = np.random.default_rng(seed)
    column, value = segment.split("=", 1)
    d = pq.read_table(path, columns=[column]).to_pandas()
    chosen = d[column] >= int(value[2:]) if value.startswith(">=") else d[column].astype(str) == value
    inside = chosen.to_numpy()
    familiar, new = dice.permutation(np.flatnonzero(~inside)), dice.permutation(np.flatnonzero(inside))
    rows, at = {}, 0
    for use, n in {"train": 40000, "threshold": 10000, "stream": BATCHES * FAMILIAR, "fresh": 20000}.items():
        rows[use] = np.arange(at, at + n)
        at += n
    new = new[:11000]
    rows |= {"new/stream": at + np.arange(2000), "new/fresh": at + 2000 + np.arange(3000)}
    rows["new/reference"] = at + np.arange(5000, len(new))
    keep = np.concatenate([familiar[:at], new])
    order = np.argsort(keep)  # reading in file order is much faster
    d = pq.read_table(path).take(keep[order]).to_pandas().iloc[np.argsort(order)].reset_index(drop=True)
    y = d.pop("fraud_bool").to_numpy(int)
    x = pd.get_dummies(d.drop(columns=["month"]), dtype=np.float32).to_numpy(np.float32)
    return x, y, rows


def stream(path: Path, segment: str, seed: int, kind: str, reviews: int, weight: int = 10) -> list[dict[str, Any]]:
    """Five batches of 4,000 applications. Each method decides on a batch before it learns from it."""
    x, y, rows = load(path, segment, seed)
    base, honest = rows["train"], rows["threshold"][y[rows["threshold"]] == 0]
    if kind == "net":
        x = scale(x[base]).transform(x).astype(np.float32)

    def with_cut(p: Score) -> tuple[Score, float]:
        return p, float(np.quantile(p(honest), 1 - FALSE_ALARMS))

    def fitted(extra: Array, truth: Array, times: int) -> tuple[Score, float]:
        i = np.concatenate([base, np.repeat(extra, times)])
        labels = np.concatenate([y[base], np.repeat(truth, times)])
        model: Any = MLPClassifier((64, 32), max_iter=5, batch_size=256, alpha=1e-2, random_state=seed)
        if kind == "boosting":
            model = HistGradientBoostingClassifier(
                max_iter=80, learning_rate=0.05, random_state=seed, early_stopping=False
            )
        return with_cut(risk_of(model.fit(x[i], labels), x))

    nothing = np.array([], int)
    alone = IsolationForest(n_estimators=200, random_state=seed).fit(x[base[y[base] == 0]])
    first = {
        "isolation forest": with_cut(risk_of(alone, x)),
        "both kinds in training": fitted(rows["new/reference"], y[rows["new/reference"]], 1),
    }
    frozen, out = fitted(nothing, nothing, 1), []
    for method, (rule, learns) in METHODS.items():
        p, cut = first.get(method, frozen)
        dice, seen = np.random.default_rng(seed), nothing
        stopped, shown, fresh = [], [], []
        for b in range(BATCHES):
            part = rows["stream"][b * FAMILIAR : (b + 1) * FAMILIAR]
            batch = np.concatenate([part, rows["new/stream"][b * NEW : (b + 1) * NEW]])
            risk = p(batch)
            stop, looked = risk > cut, pick(rule, risk, cut, reviews, dice)
            stop[looked] = y[batch[looked]] == 1
            stopped.append(stop)
            shown.append(batch)
            fresh.append(np.arange(len(batch)) >= FAMILIAR)
            seen = np.concatenate([seen, batch[looked]])
            if learns:
                p, cut = fitted(seen, y[seen], weight)
        stop, batch, is_new = map(np.concatenate, (stopped, shown, fresh))
        row = {"seed": seed, "segment": segment, "model": kind, "method": method, "reviews": len(seen)}
        for name, side in (("familiar", ~is_new), ("new", is_new)):
            row[f"stream_{name}"] = float(stop[side & (y[batch] == 0)].mean())
            row[f"stream_{name}_fraud"] = float(stop[side & (y[batch] == 1)].mean())
            later = rows["fresh" if name == "familiar" else "new/fresh"]
            row[f"fresh_{name}"] = float((p(later[y[later] == 0]) > cut).mean())
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--segment", required=True)
    parser.add_argument("--model", choices=("boosting", "net"), default="boosting")
    parser.add_argument("--reviews", type=int, default=80, help="reviews per batch of 4,000")
    a = parser.parse_args()
    warnings.filterwarnings("ignore")
    with threadpool_limits(1):
        found = stream(a.data, a.segment, a.seed, a.model, a.reviews)
    with a.out.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in found)


if __name__ == "__main__":
    main()
