"""Reference values from scikit-learn for the TypeScript ML core.

Writes:    src/lib/ml/__fixtures__/sklearn.json
Run:       .venv/bin/python scripts/gen_fixtures.py
Setup:     python3 -m venv .venv && .venv/bin/pip install numpy scipy scikit-learn

The TypeScript engine is never the source of truth: every model in src/lib/ml is tested
against the numbers produced here.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

OUT = Path(__file__).resolve().parent.parent / "src/lib/ml/__fixtures__/sklearn.json"
rng = np.random.default_rng(2026)
fixtures: dict = {}

# --- Simple linear regression -------------------------------------------------
linreg = []
for slope, intercept, noise, n in [(11.0, 250.0, 140.0, 30), (-0.8, 5.0, 2.0, 12), (0.0, 3.0, 1.0, 50)]:
    x = np.round(rng.uniform(0, 100, n), 1)
    y = np.round(intercept + slope * x + rng.normal(0, noise, n), 2)
    model = LinearRegression().fit(x.reshape(-1, 1), y)
    pred = model.predict(x.reshape(-1, 1))
    # A deliberately poor "manual" line, scored the same way
    manual = {"slope": slope + 1.5, "intercept": intercept - 20}
    manual_pred = manual["intercept"] + manual["slope"] * x
    linreg.append(
        {
            "x": x.tolist(),
            "y": y.tolist(),
            "slope": float(model.coef_[0]),
            "intercept": float(model.intercept_),
            "mse": float(mean_squared_error(y, pred)),
            "r2": float(r2_score(y, pred)),
            "manual": manual,
            "manualMse": float(mean_squared_error(y, manual_pred)),
            "manualR2": float(r2_score(y, manual_pred)),
        }
    )
fixtures["linreg"] = linreg

# --- Multiple linear regression -----------------------------------------------
multi = []
for weights, intercept, n in [([11.0, -40.0], 450.0, 40), ([2.0, -1.0, 0.5], 1.0, 25)]:
    p = len(weights)
    X = np.round(rng.uniform(0, 20, (n, p)), 1)
    X[:, 1] = np.round(0.5 * X[:, 0] + rng.normal(0, 3, n), 1)  # correlated features
    y = np.round(intercept + X @ np.array(weights) + rng.normal(0, 5, n), 2)
    model = LinearRegression().fit(X, y)
    pred = model.predict(X)
    manual = {"weights": [w + 0.5 for w in weights], "intercept": intercept - 3}
    manual_pred = manual["intercept"] + X @ np.array(manual["weights"])
    multi.append(
        {
            "X": X.tolist(),
            "y": y.tolist(),
            "weights": model.coef_.tolist(),
            "intercept": float(model.intercept_),
            "mse": float(mean_squared_error(y, pred)),
            "r2": float(r2_score(y, pred)),
            "manual": manual,
            "manualMse": float(mean_squared_error(y, manual_pred)),
            "manualR2": float(r2_score(y, manual_pred)),
        }
    )
fixtures["multi"] = multi

# --- Polynomial regression (feature scaled to [-1, 1]) ------------------------
u = np.round(rng.uniform(-1, 1, 15), 3)
u_test = np.round(rng.uniform(-1, 1, 15), 3)
truth = lambda v: 5 + 2 * v + 3 * v**2
y = np.round(truth(u) + rng.normal(0, 0.3, 15), 2)
y_test = np.round(truth(u_test) + rng.normal(0, 0.3, 15), 2)
poly = {"u": u.tolist(), "y": y.tolist(), "uTest": u_test.tolist(), "yTest": y_test.tolist(), "fits": []}
for degree in [1, 2, 3, 6, 10]:
    feats = PolynomialFeatures(degree, include_bias=False)
    model = LinearRegression().fit(feats.fit_transform(u.reshape(-1, 1)), y)
    poly["fits"].append(
        {
            "degree": degree,
            "weights": model.coef_.tolist(),
            "intercept": float(model.intercept_),
            "trainMse": float(mean_squared_error(y, model.predict(feats.transform(u.reshape(-1, 1))))),
            "testMse": float(mean_squared_error(y_test, model.predict(feats.transform(u_test.reshape(-1, 1))))),
        }
    )
fixtures["poly"] = poly

# --- Ridge and lasso (standardised, correlated features) ----------------------
n = 40
size = np.round(rng.uniform(25, 125, n))
dist = np.round(np.clip(1 + 0.08 * (size - 25) + rng.normal(0, 2.5, n), 0.5, 15.5), 1)
noise_feat = np.round(rng.normal(0, 1, n), 2)
y = np.round(450 + 11 * size - 40 * dist + rng.normal(0, 120, n))
X = StandardScaler().fit_transform(np.column_stack([size, dist, noise_feat]))
penalized = {"X": X.tolist(), "y": y.tolist(), "ridge": [], "lasso": []}
for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
    m = Ridge(alpha=alpha).fit(X, y)
    penalized["ridge"].append({"alpha": alpha, "weights": m.coef_.tolist(), "intercept": float(m.intercept_)})
for alpha in [0.01, 1.0, 10.0, 50.0, 150.0, 400.0]:
    m = Lasso(alpha=alpha, tol=1e-14, max_iter=1_000_000).fit(X, y)
    penalized["lasso"].append({"alpha": alpha, "weights": m.coef_.tolist(), "intercept": float(m.intercept_)})
fixtures["penalized"] = penalized

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(fixtures, indent=1) + "\n")
print(f"wrote {OUT}")
