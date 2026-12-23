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
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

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

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(fixtures, indent=1) + "\n")
print(f"wrote {OUT}")
