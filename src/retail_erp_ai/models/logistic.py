"""Damped Armijo IRLS L2-regularized logistic regression (pure NumPy)."""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class IRLSLogisticRegression:
    """Newton-Raphson IRLS with L2 penalty, step-norm cap, and Armijo backtracking."""

    def __init__(self, l2: float = 10.0, max_iter: int = 40, tol: float = 1e-6, max_step: float = 8.0) -> None:
        self.l2 = float(l2)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.max_step = float(max_step)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def _nll(self, Xb: np.ndarray, y: np.ndarray, w: np.ndarray, reg_vec: np.ndarray) -> float:
        z = np.clip(Xb @ w, -35.0, 35.0)
        loss = float(np.sum(np.logaddexp(0.0, z) - y * z))
        return loss + 0.5 * float(np.sum(reg_vec * w * w))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "IRLSLogisticRegression":
        n, d = X.shape
        Xb = np.column_stack([np.ones(n, dtype=np.float64), X.astype(np.float64)])
        yf = y.astype(np.float64)
        w = np.zeros(d + 1, dtype=np.float64)
        p0 = float(np.clip(yf.mean(), 1e-4, 1.0 - 1e-4))
        w[0] = np.log(p0 / (1.0 - p0))
        reg_vec = np.full(d + 1, self.l2, dtype=np.float64)
        reg_vec[0] = 1e-6  # do not shrink intercept

        cur_loss = self._nll(Xb, yf, w, reg_vec)
        for _ in range(self.max_iter):
            p = _sigmoid(Xb @ w)
            grad = Xb.T @ (p - yf) + reg_vec * w
            wt = np.maximum(p * (1.0 - p), 1e-6)
            H = (Xb.T * wt) @ Xb
            H[np.diag_indices(d + 1)] += reg_vec
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H, grad, rcond=None)[0]
            sn = float(np.linalg.norm(step))
            if sn > self.max_step:
                step = step * (self.max_step / sn)
            slope = float(np.dot(grad, step))
            if slope <= 1e-12:
                break

            alpha = 1.0
            accepted = False
            while alpha >= 1e-4:
                w_new = w - alpha * step
                new_loss = self._nll(Xb, yf, w_new, reg_vec)
                if new_loss <= cur_loss - 1e-4 * alpha * slope:
                    w = w_new
                    cur_loss = new_loss
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or alpha * float(np.linalg.norm(step)) < self.tol:
                break

        self.intercept_ = float(w[0])
        self.coef_ = w[1:].copy()
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return self.intercept_ + X @ self.coef_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.decision_function(X))

    def explain_row(self, z_row: np.ndarray) -> np.ndarray:
        """Exact additive log-odds contribution per scaled feature."""
        assert self.coef_ is not None
        return z_row * self.coef_

    def to_dict(self) -> dict[str, object]:
        assert self.coef_ is not None
        return {"intercept": self.intercept_, "coef": self.coef_.tolist(), "l2": self.l2}
