"""Marginal and class-conditional Mondrian split conformal prediction."""

from __future__ import annotations

import math

import numpy as np


def _conf_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return 1.0
    k = min(n, max(1, int(math.ceil((n + 1) * (1.0 - alpha)))))
    return float(np.sort(scores)[k - 1])


class SplitConformalClassifier:
    """Binary split conformal predictor (Marginal or class-conditional Mondrian)."""

    def __init__(self, alpha: float = 0.10, mondrian: bool = True) -> None:
        self.alpha = float(alpha)
        self.mondrian = bool(mondrian)
        self.q0_: float = 1.0
        self.q1_: float = 1.0

    def fit(self, cal_probs: np.ndarray, cal_y: np.ndarray) -> "SplitConformalClassifier":
        if not self.mondrian:
            scores = np.where(cal_y == 1, 1.0 - cal_probs, cal_probs)
            q = _conf_quantile(scores, self.alpha)
            self.q0_ = q
            self.q1_ = q
        else:
            s0 = cal_probs[cal_y == 0]
            s1 = 1.0 - cal_probs[cal_y == 1]
            self.q0_ = _conf_quantile(s0, self.alpha)
            self.q1_ = _conf_quantile(s1, self.alpha)
        return self

    def predict_sets(self, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        in0 = probs <= self.q0_
        in1 = (1.0 - probs) <= self.q1_
        return in0, in1

    def evaluate(self, probs: np.ndarray, y: np.ndarray) -> dict[str, float | bool]:
        in0, in1 = self.predict_sets(probs)
        covered = np.where(y == 1, in1, in0)
        both = in0 & in1
        empty = (~in0) & (~in1)
        m0 = y == 0
        m1 = y == 1
        return {
            "alpha": self.alpha,
            "target_coverage": round(1.0 - self.alpha, 4),
            "mondrian": self.mondrian,
            "q0": round(self.q0_, 4),
            "q1": round(self.q1_, 4),
            "marginal_coverage": round(float(np.mean(covered)), 4),
            "coverage_y0": round(float(np.mean(covered[m0])), 4) if np.any(m0) else 0.0,
            "coverage_y1": round(float(np.mean(covered[m1])), 4) if np.any(m1) else 0.0,
            "abstain_hitl_pct": round(float(np.mean(both) * 100.0), 2),
            "empty_set_pct": round(float(np.mean(empty) * 100.0), 2),
        }
