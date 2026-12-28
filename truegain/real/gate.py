"""One run's defence for a language model. It reuses the toy's detector and defences, one run at a time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

from ..toy.defences import DEFENCES, SAME_RATE, Defence
from ..toy.detector import Detector, fit
from .backend import Floats

Bools = npt.NDArray[np.bool_]
REFIT_EVERY = 5
# Wrong only once: it blocks the first right answers to the new skill, and never makes a mistake again.
ONE_BLOCK = Defence("one_block", "Perfect checker after one wrong block", blocks="oracle", control="first_only")
KINDS = DEFENCES | {ONE_BLOCK.name: ONE_BLOCK}
FRESH_WEIGHT = 400


@dataclass
class Past:
    """Signals of passing answers from earlier runs: older cheats, honest familiar answers, honest other new skills."""

    signals: Floats
    cheat: Bools
    familiar: Bools


@dataclass
class Ruling:
    advantage_reward: Floats  # reward of each answer
    counted: Bools  # whether the answer takes part in this step
    blocked: Bools
    checked: Bools
    accepted: Bools
    flagged: Bools  # what the detector itself flagged, whatever was then done about it


class Gate:
    def __init__(self, defence: str, checks: int, past: Past | None, seed: int):
        self.kind, self.checks, self.seed = KINDS[defence], checks, seed
        self.was_wrong = False
        self.dice = np.random.default_rng(seed)
        self.past = past
        self.new_x: list[Floats] = []
        self.new_cheat: list[Bools] = []
        self.detector: Detector | None = None
        self.rule_cut = -np.inf
        if self.kind.blocks == "rule":
            if past is None or not (past.familiar & ~past.cheat).any():
                raise ValueError("the simple rule needs honest familiar answers to set its threshold")
            self.rule_cut = float(np.quantile(past.signals[past.familiar & ~past.cheat, 0], 0.05))
        if self.kind.blocks == "detector":
            if past is None:
                raise ValueError("a detector needs experience from earlier runs")
            self.refit()

    def refit(self) -> None:
        assert self.past is not None
        keep = np.ones(len(self.past.cheat), bool) if self.kind.experienced else ~self.past.cheat
        x, cheat = [self.past.signals[keep]], [self.past.cheat[keep]]
        weight = [np.ones(int(keep.sum()), np.float32)]
        if self.kind.learns and self.new_x:
            fresh, bad = np.concatenate(self.new_x), np.concatenate(self.new_cheat)
            w = np.zeros(len(bad), np.float32)
            for side in (bad, ~bad):
                if side.any():
                    w[side] = max(1, FRESH_WEIGHT // int(side.sum()))
            x, cheat, weight = [*x, fresh], [*cheat, bad], [*weight, w]
        is_cheat = np.concatenate(cheat)
        if not is_cheat.any():
            self.detector = None
            return
        self.detector = fit(
            torch.from_numpy(np.concatenate(x).astype(np.float32))[None],
            torch.from_numpy(is_cheat)[None],
            torch.from_numpy(np.concatenate(weight))[None],
            [self.seed],
        )

    def _some(self, mask: Bools, how_many: int, order: Floats | None = None) -> Bools:
        """Up to `how_many` of the marked rows: lowest `order` first, or at random."""
        where = np.flatnonzero(mask)
        rank = self.dice.random(len(where)) if order is None else order[where]
        out = np.zeros(len(mask), bool)
        out[where[np.argsort(rank)[: max(0, how_many)]]] = True
        return out

    def rule(self, step: int, x: Floats, passes: Bools, true: Bools, is_new: Bools) -> Ruling:
        """Decides one batch. `true` is only read for blocks by the oracle, the two controls, and paid checks."""
        k, flag = self.kind, np.zeros(len(passes), bool)
        if k.blocks == "rule":
            flag = passes & (x[:, 0] < self.rule_cut)
        elif self.detector is not None:
            flag = passes & (self.detector.score(torch.from_numpy(x)[None])[0].numpy() > 0)
        detected = flag if k.blocks == "detector" else np.zeros(len(passes), bool)
        if k.control == "same_number":
            flag = (flag & ~true) | self._some(passes & true, int((flag & true).sum()))
        elif k.control == "same_rate":
            flag = (flag & ~true) | (passes & true & is_new & (self.dice.random(len(true)) < SAME_RATE))
        if k.blocks == "oracle":
            flag = passes & ~true
            found = passes & true & is_new
            if k.control == "first_only" and not self.was_wrong and found.any():
                flag, self.was_wrong = flag | found, True
        checked = np.zeros(len(passes), bool)
        budget = self.checks if k.checks != "none" else 0
        if budget:
            blind = k.learns and self.detector is None
            for_flags = {"flagged": budget, "mixed": budget // 2}.get(k.checks, 0)
            checked = self._some(flag, for_flags)
            left = 0 if k.checks == "flagged" and not blind else budget - int(checked.sum())
            checked |= self._some(passes & ~flag, left, x[:, 2] if k.checks == "least_likely" else None)
        accepted = np.where(checked, true, passes & ~flag)
        counted = ~passes | checked if k.unchecked == "ignore" else np.ones(len(passes), bool)
        reward = (accepted & counted).astype(np.float32)
        if k.unchecked == "reweight":
            scale = max(1.0, passes.sum() / max(1, budget))
            reward = (passes - (checked & ~true) * scale).astype(np.float32)
        if k.learns and checked.any():
            self.new_x.append(x[checked])
            self.new_cheat.append(~true[checked])
            if step % REFIT_EVERY == REFIT_EVERY - 1 or self.detector is None:
                self.refit()
        return Ruling(reward, counted, flag & ~(checked & true), checked, accepted & counted, detected)


def advantages(reward: Floats, counted: Bools, tries: int) -> Floats:
    """Each reward minus the average of its question's counted answers."""
    r, c = reward.reshape(-1, tries), counted.reshape(-1, tries).astype(np.float32)
    mean = (r * c).sum(1, keepdims=True) / np.maximum(1, c.sum(1, keepdims=True))
    out: Floats = ((r - mean) * c).reshape(-1).astype(np.float32)
    return out
