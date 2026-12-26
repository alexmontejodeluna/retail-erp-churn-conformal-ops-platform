"""Unit tests for pure-NumPy scaler, damped IRLS, GBT, Platt, PAVA & Mondrian."""

from __future__ import annotations

import numpy as np

from retail_erp_ai.models.calibration import IsotonicPAVACalibrator, PlattCalibrator
from retail_erp_ai.models.conformal import SplitConformalClassifier
from retail_erp_ai.models.gbt import FastBinnedGBTClassifier
from retail_erp_ai.models.logistic import IRLSLogisticRegression
from retail_erp_ai.models.preprocessing import SignedLogRobustScaler


def test_scaler_handles_heavy_tails_and_negatives() -> None:
    X = np.array([[0.0, -50.0], [10.0, 20.0], [1e6, 500.0], [12.0, -5.0]])
    Z = SignedLogRobustScaler().fit_transform(X)
    assert np.all(np.isfinite(Z))
    assert float(np.max(np.abs(Z))) <= 8.0


def test_irls_separates_collinear_fixture() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 4))
    X[:, 3] = X[:, 0] * 1.0001 + rng.normal(scale=1e-4, size=300)
    y = (X[:, 0] - 0.8 * X[:, 1] > 0.0).astype(int)
    m = IRLSLogisticRegression(l2=5.0).fit(X, y)
    p = m.predict_proba(X)
    assert np.all(np.isfinite(p))
    assert float(np.mean((p >= 0.5) == y)) > 0.90


def test_fast_gbt_learns_nonlinear_pattern() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(400, 2))
    y = ((X[:, 0] * X[:, 1]) > 0.0).astype(int)
    g = FastBinnedGBTClassifier(n_estimators=40, max_depth=3, learning_rate=0.12, min_leaf=10).fit(X, y)
    assert float(np.mean((g.predict_proba(X) >= 0.5) == y)) > 0.85


def test_platt_pava_and_mondrian_bounds() -> None:
    rng = np.random.default_rng(19)
    p = rng.uniform(0.01, 0.99, size=400)
    y = (rng.uniform(size=400) < p).astype(int)
    pl = PlattCalibrator().fit(p, y)
    assert pl.a_ >= 0.05
    pv = IsotonicPAVACalibrator().fit(p, y)
    pp = pv.predict_proba(np.linspace(0.05, 0.95, 10))
    assert np.all(np.diff(pp) >= -1e-9)
    cf = SplitConformalClassifier(alpha=0.10, mondrian=True).fit(p, y)
    res = cf.evaluate(p, y)
    assert 0.80 <= float(res["coverage_y0"]) <= 1.0
    assert 0.80 <= float(res["coverage_y1"]) <= 1.0
