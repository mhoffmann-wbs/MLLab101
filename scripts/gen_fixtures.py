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

# --- Classification (own generator, so the sections above keep their numbers) ---
crng = np.random.default_rng(3031)
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def blob_data(centers, n, sd):
    X = np.vstack([np.round(crng.normal(c, sd, (n, 2)), 2) for c in centers])
    y = np.repeat(np.arange(len(centers)), n)
    return X, y


def tree_arrays(t):
    tr = t.tree_
    return {
        "feature": tr.feature.tolist(),
        "threshold": tr.threshold.tolist(),
        "impurity": tr.impurity.tolist(),
        "n": tr.n_node_samples.tolist(),
    }


X2, y2 = blob_data([[2, 2], [4, 3.5]], 30, 1.0)  # two overlapping classes
X3, y3 = blob_data([[2, 2], [5, 2], [3.5, 5]], 20, 0.9)  # three classes

# Logistic regression
logistic = {"X": X2.tolist(), "y": y2.tolist(), "fits": []}
manual = {"weights": [1.0, 0.5], "intercept": -5.0}
logistic["manual"] = manual
logistic["manualLogLoss"] = float(
    log_loss(y2, 1 / (1 + np.exp(-(manual["intercept"] + X2 @ np.array(manual["weights"])))))
)
for C in [None, 1.0, 0.05]:
    kw = {"alpha": 0.0 if C is None else 1 / C}  # sklearn ≥ 1.10: alpha = 1/C
    m = LogisticRegression(**kw, tol=1e-12, max_iter=100_000).fit(X2, y2)
    logistic["fits"].append(
        {
            "C": "Infinity" if C is None else C,
            "weights": m.coef_[0].tolist(),
            "intercept": float(m.intercept_[0]),
            "proba": m.predict_proba(X2)[:, 1].tolist(),
            "logLoss": float(log_loss(y2, m.predict_proba(X2)[:, 1])),
        }
    )
fixtures["logistic"] = logistic

# k-nearest neighbours
queries = np.round(crng.uniform(0, 6, (12, 2)), 2)
knn = {"X": X3.tolist(), "y": y3.tolist(), "queries": queries.tolist(), "fits": []}
for k in [1, 3, 5, 9]:
    m = KNeighborsClassifier(n_neighbors=k).fit(X3, y3)
    dist, ind = m.kneighbors(queries)
    knn["fits"].append(
        {
            "k": k,
            "pred": m.predict(queries).tolist(),
            "proba": m.predict_proba(queries).tolist(),
            "neighbors": ind.tolist(),
            "distances": dist.tolist(),
        }
    )
fixtures["knn"] = knn

# Decision trees
trees = {"X": X3.tolist(), "y": y3.tolist(), "fits": []}
for criterion, depth in [("gini", 2), ("gini", None), ("entropy", 3)]:
    m = DecisionTreeClassifier(criterion=criterion, max_depth=depth, random_state=0).fit(X3, y3)
    trees["fits"].append(
        {"criterion": criterion, "maxDepth": "Infinity" if depth is None else depth, **tree_arrays(m),
         "pred": m.predict(queries).tolist()}
    )
u = np.round(np.sort(crng.uniform(0, 10, 40)), 2)
yr = np.round(np.sin(u) + 0.1 * u + crng.normal(0, 0.2, 40), 3)
m = DecisionTreeRegressor(max_depth=3, random_state=0).fit(u.reshape(-1, 1), yr)
trees["regression"] = {"x": u.tolist(), "y": yr.tolist(), **tree_arrays(m),
                       "value": m.tree_.value[:, 0, 0].tolist()}
fixtures["tree"] = trees

# Gradient boosting (stumps and depth-2 trees)
boost = {"X": X2.tolist(), "y": y2.tolist(), "classifier": [], "x": u.tolist(), "yr": yr.tolist(), "regressor": []}
for depth, lr in [(1, 0.3), (2, 0.1)]:
    m = GradientBoostingClassifier(n_estimators=20, learning_rate=lr, max_depth=depth, random_state=0).fit(X2, y2)
    staged = [p[:, 1].tolist() for p in m.staged_predict_proba(X2)]
    boost["classifier"].append({"maxDepth": depth, "learningRate": lr, "stages": {s: staged[s - 1] for s in [1, 5, 20]}})
    m = GradientBoostingRegressor(n_estimators=20, learning_rate=lr, max_depth=depth, random_state=0).fit(u.reshape(-1, 1), yr)
    staged = [p.tolist() for p in m.staged_predict(u.reshape(-1, 1))]
    boost["regressor"].append({"maxDepth": depth, "learningRate": lr, "stages": {s: staged[s - 1] for s in [1, 5, 20]}})
fixtures["boosting"] = boost

# Support vector machines
svm = {"X": X2.tolist(), "y": y2.tolist(), "linear": [], "rbf": []}
# At C ≥ 30 libsvm stops short of the optimum on this data (the TS solver reaches a lower objective)
for C in [0.05, 1.0, 10.0]:
    m = SVC(kernel="linear", C=C, tol=1e-10).fit(X2, y2)
    svm["linear"].append(
        {"C": C, "weights": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
         "support": sorted(m.support_.tolist()), "decision": m.decision_function(X2).tolist()}
    )
for C, gamma in [(1.0, 0.5), (10.0, 2.0)]:
    m = SVC(kernel="rbf", C=C, gamma=gamma, tol=1e-10).fit(X2, y2)
    svm["rbf"].append({"C": C, "gamma": gamma, "decision": m.decision_function(queries).tolist(),
                       "nSupport": int(m.support_.size)})
svm["queries"] = queries.tolist()
fixtures["svm"] = svm

# Naive Bayes
counts = crng.poisson(1.0, (30, 6))
counts[:15, :3] += crng.poisson(1.5, (15, 3))
yc = np.repeat([0, 1], 15)
counts_q = crng.poisson(1.2, (5, 6))
nb = {"counts": counts.tolist(), "yc": yc.tolist(), "countsQ": counts_q.tolist(), "multinomial": []}
for alpha in [1.0, 0.1]:
    m = MultinomialNB(alpha=alpha).fit(counts, yc)
    nb["multinomial"].append({"alpha": alpha, "featureLogProb": m.feature_log_prob_.tolist(),
                              "classLogPrior": m.class_log_prior_.tolist(), "proba": m.predict_proba(counts_q).tolist()})
m = GaussianNB().fit(X3, y3)
nb["gaussian"] = {"X": X3.tolist(), "y": y3.tolist(), "means": m.theta_.tolist(), "variances": m.var_.tolist(),
                  "queries": queries.tolist(), "proba": m.predict_proba(queries).tolist()}
fixtures["nb"] = nb

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(fixtures, indent=1) + "\n")
print(f"wrote {OUT}")
