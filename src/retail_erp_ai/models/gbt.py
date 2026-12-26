"""Fast histogram-binned (uint8) Gradient Boosted Trees in pure NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


@dataclass
class _Node:
    is_leaf: bool
    value: float = 0.0
    feat: int = -1
    thresh: int = -1
    left: Optional["_Node"] = None
    right: Optional["_Node"] = None


class FastBinnedGBTClassifier:
    """Binary log-loss GBT using quantile uint8 bins for fast pure-NumPy training."""

    def __init__(
        self,
        n_estimators: int = 60,
        max_depth: int = 3,
        learning_rate: float = 0.07,
        min_leaf: int = 25,
        n_bins: int = 32,
        l2_leaf: float = 2.0,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = int(max_depth)
        self.learning_rate = float(learning_rate)
        self.min_leaf = int(min_leaf)
        self.n_bins = int(n_bins)
        self.l2_leaf = float(l2_leaf)
        self.edges_: list[np.ndarray] = []
        self.trees_: list[_Node] = []
        self.base_score_: float = 0.0
        self.used_features_: set[int] = set()

    def _fit_bins(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        Xb = np.empty((n, d), dtype=np.uint8)
        qs = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
        self.edges_ = []
        for j in range(d):
            col = X[:, j]
            e = np.unique(np.quantile(col, qs))
            self.edges_.append(e)
            Xb[:, j] = np.searchsorted(e, col, side="right").astype(np.uint8)
        return Xb

    def _bin(self, X: np.ndarray) -> np.ndarray:
        n, d = X.shape
        Xb = np.empty((n, d), dtype=np.uint8)
        for j in range(d):
            Xb[:, j] = np.searchsorted(self.edges_[j], X[:, j], side="right").astype(np.uint8)
        return Xb

    def _leaf_val(self, g: np.ndarray, h: np.ndarray) -> float:
        return float(-np.sum(g) / (np.sum(h) + self.l2_leaf))

    def _build(self, Xb: np.ndarray, g: np.ndarray, h: np.ndarray, idx: np.ndarray, depth: int) -> _Node:
        if depth >= self.max_depth or len(idx) < 2 * self.min_leaf:
            return _Node(is_leaf=True, value=self._leaf_val(g[idx], h[idx]))
        gi = g[idx]
        hi = h[idx]
        G_tot = float(np.sum(gi))
        H_tot = float(np.sum(hi))
        base_score = (G_tot * G_tot) / (H_tot + self.l2_leaf)
        best_gain = 1e-6
        best_f = -1
        best_t = -1
        n_feats = Xb.shape[1]

        for j in range(n_feats):
            max_b = len(self.edges_[j]) + 1
            if max_b <= 1:
                continue
            col = Xb[idx, j]
            g_hist = np.bincount(col, weights=gi, minlength=max_b)
            h_hist = np.bincount(col, weights=hi, minlength=max_b)
            c_hist = np.bincount(col, minlength=max_b)
            g_l = np.cumsum(g_hist[:-1])
            h_l = np.cumsum(h_hist[:-1])
            c_l = np.cumsum(c_hist[:-1])
            c_r = len(idx) - c_l
            valid = (c_l >= self.min_leaf) & (c_r >= self.min_leaf)
            if not np.any(valid):
                continue
            g_r = G_tot - g_l
            h_r = H_tot - h_l
            gain = (g_l * g_l) / (h_l + self.l2_leaf) + (g_r * g_r) / (h_r + self.l2_leaf) - base_score
            gain = np.where(valid, gain, -1.0)
            t = int(np.argmax(gain))
            if float(gain[t]) > best_gain:
                best_gain = float(gain[t])
                best_f = j
                best_t = t

        if best_f < 0:
            return _Node(is_leaf=True, value=self._leaf_val(gi, hi))
        self.used_features_.add(best_f)
        mask = Xb[idx, best_f] <= best_t
        return _Node(
            is_leaf=False,
            feat=best_f,
            thresh=best_t,
            left=self._build(Xb, g, h, idx[mask], depth + 1),
            right=self._build(Xb, g, h, idx[~mask], depth + 1),
        )

    def _predict_tree(self, node: _Node, Xb: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if node.is_leaf or len(idx) == 0:
            out[idx] = node.value
            return
        mask = Xb[idx, node.feat] <= node.thresh
        self._predict_tree(node.left, Xb, idx[mask], out)  # type: ignore[arg-type]
        self._predict_tree(node.right, Xb, idx[~mask], out)  # type: ignore[arg-type]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FastBinnedGBTClassifier":
        yf = y.astype(np.float64)
        Xb = self._fit_bins(X)
        p0 = float(np.clip(yf.mean(), 1e-4, 1.0 - 1e-4))
        self.base_score_ = float(np.log(p0 / (1.0 - p0)))
        F = np.full(len(yf), self.base_score_, dtype=np.float64)
        self.trees_ = []
        self.used_features_ = set()
        all_idx = np.arange(len(yf), dtype=np.int64)

        for _ in range(self.n_estimators):
            p = _sigmoid(F)
            g = p - yf
            h = np.maximum(p * (1.0 - p), 1e-5)
            tree = self._build(Xb, g, h, all_idx, 0)
            pred = np.zeros(len(yf), dtype=np.float64)
            self._predict_tree(tree, Xb, all_idx, pred)
            F += self.learning_rate * pred
            self.trees_.append(tree)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        Xb = self._bin(X)
        F = np.full(len(X), self.base_score_, dtype=np.float64)
        all_idx = np.arange(len(X), dtype=np.int64)
        pred = np.empty(len(X), dtype=np.float64)
        for tree in self.trees_:
            self._predict_tree(tree, Xb, all_idx, pred)
            F += self.learning_rate * pred
        return F

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.decision_function(X))
