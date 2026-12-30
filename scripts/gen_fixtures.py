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

# Multinomial (softmax) logistic regression on the three classes (no random draws: X3 is reused)
softmax_fx = {"X": X3.tolist(), "y": y3.tolist(), "fits": []}
manual3 = {"weights": [[-1.0, -1.0], [1.0, -1.0], [0.0, 1.5]], "intercepts": [5.0, -1.0, -4.0]}
z3 = np.array(manual3["intercepts"]) + X3 @ np.array(manual3["weights"]).T
p3 = np.exp(z3 - z3.max(1, keepdims=True))
softmax_fx["manual"] = manual3
softmax_fx["manualLogLoss"] = float(log_loss(y3, p3 / p3.sum(1, keepdims=True)))
for C in [None, 1.0, 0.05]:
    kw = {"alpha": 0.0 if C is None else 1 / C}
    m = LogisticRegression(**kw, tol=1e-12, max_iter=100_000).fit(X3, y3)
    softmax_fx["fits"].append(
        {
            "C": "Infinity" if C is None else C,
            "weights": m.coef_.tolist(),
            "intercepts": m.intercept_.tolist(),
            "proba": m.predict_proba(X3).tolist(),
            "logLoss": float(log_loss(y3, m.predict_proba(X3))),
        }
    )
fixtures["softmax"] = softmax_fx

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
# Includes the extremes of the moons example: nearly linear (γ = 0.01) and islands (γ = 100)
for C, gamma in [(1.0, 0.5), (10.0, 2.0), (0.1, 0.01), (1.0, 100.0), (100.0, 1.0)]:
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


# --- Model evaluation (own generator, so the sections above keep their numbers) ---
erng = np.random.default_rng(4041)
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_val_score, learning_curve
from sklearn.pipeline import make_pipeline

# Threshold metrics, ROC and precision-recall curves (scores with ties)
y_cls = np.r_[np.zeros(30, int), np.ones(12, int)]
scores = np.round(np.r_[erng.beta(2, 5, 30), erng.beta(5, 2, 12)], 1)
order = erng.permutation(len(y_cls))
y_cls, scores = y_cls[order], scores[order]
thresholds = {}
for th in [0.0, 0.25, 0.5, 0.7, 1.01]:
    pred = (scores >= th).astype(int)
    thresholds[str(th)] = {
        "precision": float(precision_score(y_cls, pred, zero_division=0)),
        "recall": float(recall_score(y_cls, pred)),
        "f1": float(f1_score(y_cls, pred, zero_division=0)),
    }
inf_str = lambda v: ["Infinity" if np.isinf(t) else float(t) for t in v]
roc_all = roc_curve(y_cls, scores, drop_intermediate=False)
roc_drop = roc_curve(y_cls, scores)
pr = precision_recall_curve(y_cls, scores)
fixtures["evaluation"] = {
    "y": y_cls.tolist(),
    "scores": scores.tolist(),
    "thresholds": thresholds,
    "roc": {"fpr": roc_all[0].tolist(), "tpr": roc_all[1].tolist(), "thresholds": inf_str(roc_all[2])},
    "rocDropped": {"fpr": roc_drop[0].tolist(), "tpr": roc_drop[1].tolist(), "thresholds": inf_str(roc_drop[2])},
    "pr": {"precision": pr[0].tolist(), "recall": pr[1].tolist(), "thresholds": pr[2].tolist()},
    "auc": float(roc_auc_score(y_cls, scores)),
    "averagePrecision": float(average_precision_score(y_cls, scores)),
}

# Folds: KFold and StratifiedKFold without shuffling (uneven sizes, unsorted labels)
y_strat = erng.choice([0, 1, 2], size=23, p=[0.5, 0.3, 0.2])
fixtures["folds"] = {
    "n": 23,
    "kfold": {str(k): [t.tolist() for _, t in KFold(k).split(np.zeros(23))] for k in [2, 5, 23]},
    "y": y_strat.tolist(),
    "stratified": {str(k): [t.tolist() for _, t in StratifiedKFold(k).split(np.zeros(23), y_strat)] for k in [2, 3, 5]},
}

# Cross-validation and learning curve of polynomial regression
truth_fn = lambda v: 4.2 + 2.25 * v**2
u_cv = np.round(erng.uniform(-1, 1, 30), 2)
y_cv = np.round(truth_fn(u_cv) + erng.normal(0, 0.35, 30), 2)
cv = {"u": u_cv.tolist(), "y": y_cv.tolist(), "degrees": []}
for degree in [1, 2, 5]:
    model = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())
    s = cross_val_score(model, u_cv.reshape(-1, 1), y_cv, cv=KFold(5), scoring="neg_mean_squared_error")
    sizes, tr, te = learning_curve(model, u_cv.reshape(-1, 1), y_cv, cv=KFold(5), train_sizes=[8, 14, 24],
                                   scoring="neg_mean_squared_error", shuffle=False)
    cv["degrees"].append({"degree": degree, "foldMse": (-s).tolist(), "sizes": sizes.tolist(),
                          "trainMse": (-tr).tolist(), "testMse": (-te).tolist()})
fixtures["cv"] = cv

# Bias-variance decomposition over resampled training sets
grid = np.linspace(-1, 1, 21)
samples = []
for _ in range(15):
    u_s = np.round(erng.uniform(-1, 1, 12), 2)
    samples.append({"u": u_s.tolist(), "y": np.round(truth_fn(u_s) + erng.normal(0, 0.35, 12), 2).tolist()})
bv = {"grid": grid.tolist(), "truth": truth_fn(grid).tolist(), "noiseSd": 0.35, "samples": samples, "degrees": []}
for degree in [0, 1, 2, 6]:
    preds = []
    for smp in samples:
        uu = np.array(smp["u"]).reshape(-1, 1)
        if degree == 0:
            preds.append(np.full(grid.size, np.mean(smp["y"])))
            continue
        model = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression()).fit(uu, smp["y"])
        preds.append(model.predict(grid.reshape(-1, 1)))
    preds = np.array(preds)
    mean_pred = preds.mean(axis=0)
    bv["degrees"].append({"degree": degree, "meanPred": mean_pred.tolist(),
                          "bias2": float(np.mean((mean_pred - truth_fn(grid)) ** 2)),
                          "variance": float(np.mean(preds.var(axis=0)))})
fixtures["biasVariance"] = bv

# Grid search over (C, gamma) of an RBF SVM, stratified 5-fold
from sklearn.datasets import make_moons
Xm, ym = make_moons(60, noise=0.3, random_state=7)
Xm = np.round(Xm, 2)
param_grid = {"C": [0.1, 1.0, 10.0], "gamma": [0.1, 1.0, 10.0]}
gs = GridSearchCV(SVC(kernel="rbf", tol=1e-10), param_grid, cv=StratifiedKFold(5)).fit(Xm, ym)
fixtures["gridSearch"] = {
    "X": Xm.tolist(), "y": ym.tolist(),
    "params": [{"C": p["C"], "gamma": p["gamma"]} for p in gs.cv_results_["params"]],
    "mean": gs.cv_results_["mean_test_score"].tolist(),
    "std": gs.cv_results_["std_test_score"].tolist(),
    "best": int(gs.best_index_),
}

# --- Unsupervised learning ------------------------------------------------------
import warnings

from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

urng = np.random.default_rng(55)

# K-Means: Lloyd from a fixed (poor) start, run to strict convergence; elbow with k-means++ restarts
Xk = np.round(np.vstack([c + urng.normal(0, 1.0, (15, 2)) for c in [[2, 2], [7, 3], [4, 7]]]), 2)
km_init = np.array([[0.0, 0.0], [1.0, 8.0], [9.0, 9.0]])
km = KMeans(3, init=km_init, n_init=1, algorithm="lloyd", tol=0, max_iter=300).fit(Xk)
fixtures["kmeans"] = {
    "X": Xk.tolist(),
    "init": km_init.tolist(),
    "centroids": km.cluster_centers_.tolist(),
    "labels": km.labels_.tolist(),
    "inertia": float(km.inertia_),
    "elbow": [float(KMeans(k, n_init=20, random_state=0).fit(Xk).inertia_) for k in range(1, 7)],
    "silhouette": float(silhouette_score(Xk, km.labels_)),
}

# Cluster scores: the K-Means labels and a hand-made grouping (ids 7/2/5, one point alone, one misplaced)
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_samples
cs_hand = np.array([7] * 15 + [2] * 15 + [5] * 15)
cs_hand[3] = 2
cs_hand[44] = 9
fixtures["clusterScores"] = {
    "cases": [
        {
            "labels": lab.tolist(),
            "samples": silhouette_samples(Xk, lab).tolist(),
            "calinskiHarabasz": float(calinski_harabasz_score(Xk, lab)),
            "daviesBouldin": float(davies_bouldin_score(Xk, lab)),
        }
        for lab in [km.labels_, cs_hand]
    ],
}

# Gap statistic: reference sets uniform in the bounding box, drawn with the app's mulberry32 so
# that both sides cluster exactly the same reference data
def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return (x * y) & 0xFFFFFFFF

    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return nxt


def gap_refs(X, B, seed):
    nxt = mulberry32(seed)
    lo, hi = X.min(axis=0), X.max(axis=0)
    return [np.array([[lo[j] + nxt() * (hi[j] - lo[j]) for j in range(X.shape[1])] for _ in X]) for _ in range(B)]


def gap_case(X, B=10, seed=0, k_max=5):
    refs = gap_refs(X, B, seed)
    ks = range(1, k_max + 1)
    log_w = np.array([np.log(KMeans(k, n_init=50, random_state=0).fit(X).inertia_) for k in ks])
    ref_log_w = np.array([[np.log(KMeans(k, n_init=10, random_state=0).fit(R).inertia_) for k in ks] for R in refs])
    gap = ref_log_w.mean(axis=0) - log_w
    s = ref_log_w.std(axis=0) * np.sqrt(1 + 1 / B)
    chosen = next((k for k in range(1, k_max) if gap[k - 1] >= gap[k] - s[k]), k_max)
    return {"X": X.tolist(), "B": B, "seed": seed, "kMax": k_max, "refs": [R.tolist() for R in refs],
            "logW": log_w.tolist(), "refLogW": ref_log_w.tolist(), "gap": gap.tolist(), "s": s.tolist(),
            "chosen": int(chosen)}


fixtures["gapStatistic"] = [gap_case(Xk), gap_case(np.round(np.random.default_rng(31).normal(5, 1.2, (40, 2)), 2), seed=3)]

# DBSCAN on two moons with scattered noise; k-distance as in NearestNeighbors (the point itself counts)
from sklearn.datasets import make_moons as _moons
Xd, _ = _moons(50, noise=0.06, random_state=3)
Xd = np.round(np.vstack([Xd, urng.uniform([-1.2, -0.8], [2.2, 1.3], (8, 2))]), 2)
db_cases = []
for eps, ms in [(0.15, 3), (0.2, 5), (0.3, 4), (0.5, 10)]:
    db = DBSCAN(eps=eps, min_samples=ms).fit(Xd)
    db_cases.append({"eps": eps, "minSamples": ms, "labels": db.labels_.tolist(),
                     "core": db.core_sample_indices_.tolist()})
fixtures["dbscan"] = {
    "X": Xd.tolist(),
    "cases": db_cases,
    "kDistance": {str(k): NearestNeighbors(n_neighbors=k).fit(Xd).kneighbors(Xd)[0][:, -1].tolist() for k in [2, 4]},
}

# HDBSCAN (excess of mass): labels and the condensed tree's cluster rows (parent, child, lambda, size),
# with condensed ids counted from 0 (sklearn: id - n). Moons with noise have tied distances; the
# second set mixes a dense and a sparse blob.
from sklearn.cluster import HDBSCAN
from sklearn.cluster._hdbscan._tree import _condense_tree

hrng = np.random.default_rng(71)
Xmix = np.round(np.vstack([hrng.normal([1, 1], 0.15, (20, 2)), hrng.normal([3, 2], 0.6, (25, 2)),
                           hrng.uniform(-1, 5, (6, 2))]), 2)
hdb_sets = []
for Xs, params in [(Xd, [(5, None), (8, None), (4, 2)]), (Xmix, [(5, None), (3, None), (10, None), (6, 3)])]:
    cases = []
    for mcs, ms in params:
        h = HDBSCAN(min_cluster_size=mcs, min_samples=ms).fit(Xs)
        ct = _condense_tree(h._single_linkage_tree_, mcs)
        n = len(Xs)
        rows = [[int(r["parent"]) - n, int(r["child"]) - n, float(r["value"]), int(r["cluster_size"])]
                for r in ct if r["cluster_size"] > 1]
        cases.append({"minClusterSize": mcs, "minSamples": ms or mcs, "labels": h.labels_.tolist(),
                      "clusterRows": rows})
    hdb_sets.append({"X": Xs.tolist(), "cases": cases})
fixtures["hdbscan"] = hdb_sets
# OPTICS: the ordering, reachability (inf as "Infinity"), predecessors, xi labels and hierarchy,
# and cuts at several eps (cluster_optics_dbscan)
from sklearn.cluster import OPTICS, cluster_optics_dbscan

def _inf(a):
    return ["Infinity" if np.isinf(v) else float(v) for v in a]

opt_sets = []
for Xs in [Xd, Xmix]:
    cases = []
    for ms in [3, 5, 8]:
        o = OPTICS(min_samples=ms).fit(Xs)
        case = {"minSamples": ms, "ordering": o.ordering_.tolist(), "reachability": _inf(o.reachability_),
                "core": _inf(o.core_distances_), "predecessor": o.predecessor_.tolist(), "xi": [], "cut": []}
        for xi in [0.05, 0.1, 0.2]:
            ox = OPTICS(min_samples=ms, xi=xi).fit(Xs)
            case["xi"].append({"xi": xi, "labels": ox.labels_.tolist(),
                               "clusters": ox.cluster_hierarchy_.tolist()})
        for eps in [0.1, 0.2, 0.35]:
            case["cut"].append({"eps": eps, "labels": cluster_optics_dbscan(
                reachability=o.reachability_, core_distances=o.core_distances_,
                ordering=o.ordering_, eps=eps).tolist()})
        cases.append(case)
    opt_sets.append({"X": Xs.tolist(), "cases": cases})
fixtures["optics"] = opt_sets

# numpy's unstable default argsort, which orders equal MST edges in sklearn
arng = np.random.default_rng(72)
fixtures["argsort"] = [{"v": v.tolist(), "order": np.argsort(v).tolist()}
                       for v in [arng.integers(0, 4, 15).astype(float), arng.integers(0, 6, 40).astype(float),
                                 arng.integers(0, 20, 257).astype(float), np.zeros(33), np.arange(50.0)[::-1].copy()]]

# Hierarchical clustering (scipy linkage; unrounded points avoid tied distances)
Xh = urng.uniform(0, 10, (14, 2))
hier = {"X": Xh.tolist(), "methods": {}}
for method in ["single", "complete", "average", "ward"]:
    Z = linkage(Xh, method)
    hier["methods"][method] = {
        "Z": Z.tolist(),
        "leaves": dendrogram(Z, no_plot=True)["leaves"],
        "maxclust": {str(k): fcluster(Z, k, "maxclust").tolist() for k in [2, 3, 5]},
    }
fixtures["hierarchical"] = hier

# Gaussian mixture, full covariances, EM from a fixed start for a fixed number of iterations
def _cloud(mean, cov, n):
    return urng.multivariate_normal(mean, cov, n)
Xg = np.round(np.vstack([
    _cloud([2, 3], [[1.2, 0.9], [0.9, 1.0]], 35),
    _cloud([6, 6], [[0.4, 0.0], [0.0, 1.5]], 30),
    _cloud([7, 2], [[1.0, -0.5], [-0.5, 0.6]], 25),
]), 2)
g_init = {"weights": [1 / 3, 1 / 3, 1 / 3], "means": [[3.0, 5.0], [5.0, 5.0], [6.0, 3.0]],
          "covs": [np.eye(2).tolist()] * 3}
gmm = {"X": Xg.tolist(), "init": g_init, "runs": []}
for iters in [1, 3, 25]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        g = GaussianMixture(3, covariance_type="full", tol=0, max_iter=iters, weights_init=g_init["weights"],
                            means_init=g_init["means"], precisions_init=[np.linalg.inv(c) for c in g_init["covs"]]).fit(Xg)
    gmm["runs"].append({"iterations": iters, "weights": g.weights_.tolist(), "means": g.means_.tolist(),
                        "covs": g.covariances_.tolist(), "score": float(g.score(Xg)),
                        "proba": g.predict_proba(Xg[:5]).tolist()})
fixtures["gmm"] = gmm

# The same EM for every covariance type (covariances expanded to full 2×2 matrices)
def _full_covs(g):
    t, c = g.covariance_type, g.covariances_
    if t == "full": return c
    if t == "tied": return np.repeat(c[None], g.n_components, 0)
    if t == "diag": return np.array([np.diag(v) for v in c])
    return np.array([np.eye(2) * v for v in c])
# The start covariances are identities, in each type's own shape
_unit_precisions = {"full": np.array([np.eye(2)] * 3), "tied": np.eye(2), "diag": np.ones((3, 2)),
                    "spherical": np.ones(3)}
gmm_types = {}
for cov_type in ["spherical", "diag", "tied", "full"]:
    runs = []
    for iters in [1, 5]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            g = GaussianMixture(3, covariance_type=cov_type, tol=0, max_iter=iters, weights_init=g_init["weights"],
                                means_init=g_init["means"], precisions_init=_unit_precisions[cov_type]).fit(Xg)
        runs.append({"iterations": iters, "weights": g.weights_.tolist(), "means": g.means_.tolist(),
                     "covs": _full_covs(g).tolist(), "score": float(g.score(Xg)), "bic": float(g.bic(Xg))})
    gmm_types[cov_type] = runs
fixtures["gmmTypes"] = gmm_types

# PCA: 2-D correlated points, and 6-D data reconstructed from k components
X2 = np.round(urng.multivariate_normal([170, 172], [[60, 55], [55, 64]], 40), 1)
X6 = urng.normal(0, 1, (30, 3)) @ urng.normal(0, 1, (3, 6)) + urng.normal(0, 0.2, (30, 6))
pca_cases = []
for Xp in [X2, X6]:
    p_all = PCA().fit(Xp)
    rec = {}
    for k in range(1, Xp.shape[1] + 1):
        pk = PCA(k).fit(Xp)
        rec[str(k)] = float(np.mean((pk.inverse_transform(pk.transform(Xp)) - Xp) ** 2))
    pca_cases.append({"X": Xp.tolist(), "mean": p_all.mean_.tolist(), "components": p_all.components_.tolist(),
                      "explainedVariance": p_all.explained_variance_.tolist(),
                      "ratio": p_all.explained_variance_ratio_.tolist(),
                      "scores": p_all.transform(Xp)[:5].tolist(), "reconstructionMse": rec})
fixtures["pca"] = pca_cases

# Adjusted Rand index of clusterings against a reference
from sklearn.metrics import adjusted_rand_score
ari_a = urng.integers(0, 3, 40)
ari_b = np.where(urng.uniform(size=40) < 0.7, ari_a, urng.integers(0, 4, 40))
fixtures["ari"] = {
    "a": ari_a.tolist(), "b": ari_b.tolist(), "ab": float(adjusted_rand_score(ari_a, ari_b)),
    "dbscan": float(adjusted_rand_score(db_cases[2]["labels"], db_cases[3]["labels"])),
    "single": float(adjusted_rand_score([0] * 5, [0, 0, 1, 1, 2])),
}

# --- Time series ------------------------------------------------------------------
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, pacf

trng = np.random.default_rng(66)
months = np.arange(96)
monthly = np.round(200 + 1.5 * months + 30 * np.sin(2 * np.pi * (months - 3) / 12) + trng.normal(0, 8, 96), 1)

# Classical additive decomposition (even and odd period)
nan_null = lambda v: [None if np.isnan(x) else float(x) for x in v]
weekly_like = np.round(50 + 0.2 * np.arange(50) + 5 * np.sin(2 * np.pi * np.arange(50) / 7) + trng.normal(0, 1, 50), 2)
decomp = []
# A season that grows with the level, for the multiplicative model (own generator: keeps trng's draws)
mrng = np.random.default_rng(67)
growing = np.round((20 + 0.6 * months) * (1 + 0.4 * np.sin(2 * np.pi * (months - 3) / 12)) + mrng.normal(0, 2, 96), 1)
for series, period, model in [(monthly, 12, "additive"), (weekly_like, 7, "additive"), (growing, 12, "multiplicative")]:
    d = seasonal_decompose(series, model=model, period=period)
    decomp.append({"y": series.tolist(), "period": period, "model": model, "trend": nan_null(d.trend),
                   "seasonal": d.seasonal.tolist(), "resid": nan_null(d.resid)})
fixtures["decompose"] = decomp

# Baseline forecasts and error metrics (train 84 months, test 12)
train, test = monthly[:84], monthly[84:]
h = np.arange(1, 13)
base = {
    "naive": np.repeat(train[-1], 12),
    "seasonalNaive": np.tile(train[-12:], 1),
    "mean": np.repeat(train.mean(), 12),
    "drift": train[-1] + h * (train[-1] - train[0]) / (len(train) - 1),
}
scale = np.mean(np.abs(train[12:] - train[:-12]))  # MASE scale: in-sample seasonal naive MAE
fixtures["baselines"] = {
    "train": train.tolist(), "test": test.tolist(), "m": 12,
    "forecasts": {k: v.tolist() for k, v in base.items()},
    "mae": {k: float(mean_absolute_error(test, v)) for k, v in base.items()},
    "rmse": {k: float(np.sqrt(np.mean((test - v) ** 2))) for k, v in base.items()},
    "mape": {k: float(mean_absolute_percentage_error(test, v)) for k, v in base.items()},
    "mase": {k: float(mean_absolute_error(test, v) / scale) for k, v in base.items()},
}

# The same with a weekly season and a horizon longer than one season (train 36 days, test 14, m = 7)
wtrain, wtest = weekly_like[:36], weekly_like[36:]
wh = np.arange(1, 15)
wbase = {
    "naive": np.repeat(wtrain[-1], 14),
    "seasonalNaive": np.tile(wtrain[-7:], 2),
    "mean": np.repeat(wtrain.mean(), 14),
    "drift": wtrain[-1] + wh * (wtrain[-1] - wtrain[0]) / (len(wtrain) - 1),
}
wscale = np.mean(np.abs(wtrain[7:] - wtrain[:-7]))
fixtures["baselinesWeekly"] = {
    "train": wtrain.tolist(), "test": wtest.tolist(), "m": 7,
    "forecasts": {k: v.tolist() for k, v in wbase.items()},
    "mae": {k: float(mean_absolute_error(wtest, v)) for k, v in wbase.items()},
    "rmse": {k: float(np.sqrt(np.mean((wtest - v) ** 2))) for k, v in wbase.items()},
    "mape": {k: float(mean_absolute_percentage_error(wtest, v)) for k, v in wbase.items()},
    "mase": {k: float(mean_absolute_error(wtest, v) / wscale) for k, v in wbase.items()},
}

# Exponential smoothing: known parameters and states, then optimised smoothing parameters
init_season = (monthly[:12] - monthly[:12].mean()).round(2)
ets_cases = []
for name, kw, params, known in [
    ("ses", {}, {"smoothing_level": 0.3}, {"initial_level": float(monthly[0])}),
    ("holt", {"trend": "add"}, {"smoothing_level": 0.4, "smoothing_trend": 0.1},
     {"initial_level": float(monthly[0]), "initial_trend": 1.0}),
    ("holtWinters", {"trend": "add", "seasonal": "add", "seasonal_periods": 12},
     {"smoothing_level": 0.3, "smoothing_trend": 0.05, "smoothing_seasonal": 0.2},
     {"initial_level": float(monthly[:12].mean()), "initial_trend": 1.2, "initial_seasonal": init_season.tolist()}),
]:
    model = ExponentialSmoothing(train, initialization_method="known", **kw, **known)
    fixed = model.fit(**params, optimized=False)
    opt = model.fit()
    ets_cases.append({
        "name": name, "y": train.tolist(), "known": known, "params": params,
        "fitted": fixed.fittedvalues.tolist(), "forecast": fixed.forecast(12).tolist(), "sse": float(fixed.sse),
        "optimized": {"alpha": float(opt.params["smoothing_level"]),
                      "beta": float(opt.params.get("smoothing_trend", np.nan)) if "trend" in kw else None,
                      "gamma": float(opt.params.get("smoothing_seasonal", np.nan)) if "seasonal" in kw else None,
                      "sse": float(opt.sse)},
    })
# Holt-Winters with a multiplicative season on the growing series (known start states)
gtrain = growing[:84]
g_level = float(gtrain[:12].mean())
model = ExponentialSmoothing(gtrain, trend="add", seasonal="mul", seasonal_periods=12, initialization_method="known",
                             initial_level=g_level, initial_trend=0.6,
                             initial_seasonal=(gtrain[:12] / g_level).round(4).tolist())
params = {"smoothing_level": 0.2, "smoothing_trend": 0.05, "smoothing_seasonal": 0.15}
fixed, opt = model.fit(**params, optimized=False), model.fit()
ets_cases.append({
    "name": "holtWintersMul", "seasonal": "mul", "y": gtrain.tolist(),
    "known": {"initial_level": g_level, "initial_trend": 0.6,
              "initial_seasonal": (gtrain[:12] / g_level).round(4).tolist()},
    "params": params, "fitted": fixed.fittedvalues.tolist(), "forecast": fixed.forecast(12).tolist(),
    "sse": float(fixed.sse),
    "optimized": {"alpha": float(opt.params["smoothing_level"]), "beta": float(opt.params["smoothing_trend"]),
                  "gamma": float(opt.params["smoothing_seasonal"]), "sse": float(opt.sse)},
})
fixtures["ets"] = ets_cases

# statsmodels' heuristic start states (FPP3 section 2.6), and the fits that start from them
from statsmodels.tsa.exponential_smoothing.initialization import _initialization_heuristic
ets_heuristic = []
for y_h, trend, seasonal, period in [(train, "add", "add", 12), (gtrain, "add", "add", 12), (gtrain, "add", "mul", 12),
                                     (weekly_like, "add", "add", 7), (train, "add", None, None), (train, None, None, None)]:
    lvl, tr, seas = _initialization_heuristic(y_h, trend=trend, seasonal=seasonal, seasonal_periods=period)
    case = {"y": y_h.tolist(), "trend": trend is not None, "seasonal": seasonal, "period": period or 0,
            "level": float(lvl), "initTrend": None if tr is None else float(tr),
            "initSeasonal": None if seas is None else seas.tolist()}
    if seasonal and len(y_h) == 84:
        res = ExponentialSmoothing(y_h, trend=trend, seasonal=seasonal, seasonal_periods=period,
                                   initialization_method="heuristic").fit()
        case["optimized"] = {"alpha": float(res.params["smoothing_level"]), "sse": float(res.sse)}
    ets_heuristic.append(case)
fixtures["etsHeuristic"] = ets_heuristic

# ACF / PACF, AR by OLS on the differenced series, ARMA(1,1) by maximum likelihood
n_ar = 160
e = trng.normal(0, 1, n_ar + 50)
dx = np.zeros(n_ar + 50)
for t in range(2, n_ar + 50):
    dx[t] = 0.3 + 0.6 * dx[t - 1] - 0.3 * dx[t - 2] + e[t]
level_series = np.round(100 + np.cumsum(dx[50:]), 2)
diffed = np.diff(level_series)
ar = AutoReg(diffed, lags=2, trend="c").fit()
arma_e = trng.normal(0, 1, 250)
arma = np.zeros(250)
for t in range(1, 250):
    arma[t] = 5 * (1 - 0.7) + 0.7 * arma[t - 1] + arma_e[t] + 0.4 * arma_e[t - 1]
arma = np.round(arma[50:], 3)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sm = SARIMAX(arma, order=(1, 0, 1), trend="c").fit(disp=False)
fixtures["arima"] = {
    "y": level_series.tolist(),
    "acf": acf(level_series, nlags=20, fft=False).tolist(),
    "acfDiff": acf(diffed, nlags=20, fft=False).tolist(),
    "pacfDiff": pacf(diffed, nlags=20, method="ywm").tolist(),
    "ar": {"const": float(ar.params[0]), "phi": ar.params[1:].tolist(), "sigma2": float(ar.sigma2),
           "forecastDiff": ar.predict(start=len(diffed), end=len(diffed) + 9).tolist()},
    "arma": {"y": arma.tolist(), "const": float(sm.params[0]), "phi": float(sm.params[1]), "theta": float(sm.params[2])},
}

# A pure MA(1) with a negative coefficient: the ACF cuts off after lag 1, the PACF fades out
ma_e = np.random.default_rng(1601).normal(0, 30, 181)
ma1 = np.round(500 + ma_e[1:] - 0.6 * ma_e[:-1])[:160]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sm1 = SARIMAX(ma1, order=(0, 0, 1), trend="c").fit(disp=False)
    bics = sorted((SARIMAX(ma1, order=(p_, 0, q_), trend="c").fit(disp=False).bic, p_, q_)
                  for p_ in range(4) for q_ in range(3))
fixtures["arimaMa1"] = {
    "y": ma1.tolist(),
    "acf": acf(ma1, nlags=10, fft=False).tolist(),
    "pacf": pacf(ma1, nlags=10, method="ywm").tolist(),
    "const": float(sm1.params[0]), "theta": float(sm1.params[1]),
    "bicBest": [bics[0][1], bics[0][2]],
}

# Additive regression with a piecewise trend, Fourier terms and holidays (Prophet's model, fitted by least squares)
days = 3 * 365
dates = pd.date_range("2023-01-01", periods=days, freq="D")
d = np.arange(days)
yr = 100 + 0.03 * d + 0.04 * np.maximum(0, d - 500) + 15 * np.sin(2 * np.pi * d / 365.25) + 8 * (dates.day_of_week >= 5)
hol = ((dates.month == 12) & (dates.day == 24)).astype(float)
yr = np.round(yr - 25 * hol + trng.normal(0, 4, days), 1)
changepoints = [250, 500, 750]
cols = [d / 365.25] + [np.maximum(0, d - c) / 365.25 for c in changepoints]
for k in (1, 2, 3):
    cols += [np.sin(2 * np.pi * k * d / 365.25), np.cos(2 * np.pi * k * d / 365.25)]
for k in (1, 2):
    cols += [np.sin(2 * np.pi * k * d / 7), np.cos(2 * np.pi * k * d / 7)]
cols.append(hol)
Xp = np.column_stack(cols)
lr = LinearRegression().fit(Xp, yr)
fixtures["additive"] = {
    "start": "2023-01-01", "y": yr.tolist(), "changepoints": changepoints, "yearlyOrder": 3, "weeklyOrder": 2,
    "holidays": [{"month": 12, "day": 24}],
    "intercept": float(lr.intercept_), "coef": lr.coef_.tolist(), "row800": Xp[800].tolist(),
    "mse": float(np.mean((lr.predict(Xp) - yr) ** 2)),
}

# Automatic changepoints: lasso on the slope changes only. sklearn cannot leave columns out of the
# penalty, so the unpenalised columns are scaled by 1e4: their coefficients shrink by the same
# factor and their share of the penalty becomes negligible.
n_hist = int(np.floor(days * 0.8))
cand = [int(round((j + 1) * (n_hist - 1) / 25)) for j in range(25)]
hinges = [np.maximum(0, d - c) / 365.25 for c in cand]
free = [d / 365.25]
for k in (1, 2, 3):
    free += [np.sin(2 * np.pi * k * d / 365.25), np.cos(2 * np.pi * k * d / 365.25)]
for k in (1, 2):
    free += [np.sin(2 * np.pi * k * d / 7), np.cos(2 * np.pi * k * d / 7)]
free.append(hol)
BIG = 1e4
Xl = np.column_stack([free[0] * BIG] + hinges + [c * BIG for c in free[1:]])
cp_lasso = []
for alpha in (0.002, 0.01, 0.05):
    las = Lasso(alpha=alpha, tol=1e-12, max_iter=1_000_000).fit(Xl, yr)
    cp_lasso.append({"alpha": alpha, "intercept": float(las.intercept_), "slope": float(las.coef_[0] * BIG),
                     "deltas": las.coef_[1:26].tolist()})
fixtures["changepointLasso"] = {"candidates": cand, "fits": cp_lasso}

# Lag, rolling and calendar features; recursive forecast with a linear model
ser = pd.Series(yr[:200], index=dates[:200])
feat = pd.DataFrame({
    "lag1": ser.shift(1), "lag7": ser.shift(7),
    "roll7": ser.shift(1).rolling(7).mean(),        # past 7 days, today excluded
    "roll7Leaky": ser.rolling(7).mean(),            # includes today: leakage
    "dow": ser.index.day_of_week,
})
ok = feat[["lag1", "lag7", "roll7"]].notna().all(axis=1)
Xl, yl = feat.loc[ok, ["lag1", "lag7", "roll7"]].to_numpy(), ser[ok].to_numpy()
lin = LinearRegression().fit(Xl, yl)
hist = list(ser.to_numpy())
rec = []
for _ in range(14):
    row = [hist[-1], hist[-7], np.mean(hist[-7:])]
    yhat = float(lin.predict([row])[0])
    rec.append(yhat)
    hist.append(yhat)
fixtures["lagFeatures"] = {
    "y": ser.tolist(), "start": "2023-01-01",
    "lag1": nan_null(feat["lag1"]), "lag7": nan_null(feat["lag7"]),
    "roll7": nan_null(feat["roll7"]), "roll7Leaky": nan_null(feat["roll7Leaky"]), "dow": feat["dow"].tolist(),
    "intercept": float(lin.intercept_), "coef": lin.coef_.tolist(), "recursive": rec,
}

# Direct multi-step: one model per horizon h. Lags and rolling means come from the origin
# t - h + 1 (shift by h - 1), the day of week from the target day t.
past = feat[["lag1", "lag7", "roll7"]]
direct, direct_fc = [], []
origin_row = [ser.iloc[-1], ser.iloc[-7], ser.iloc[-7:].mean()]
future = pd.date_range(dates[200], periods=14, freq="D")
for h in range(1, 15):
    Xd = past.shift(h - 1).assign(dow=ser.index.day_of_week).dropna()
    mh = LinearRegression().fit(Xd.to_numpy(), ser.loc[Xd.index].to_numpy())
    direct_fc.append(float(mh.predict([origin_row + [future[h - 1].day_of_week]])[0]))
    if h in (1, 3, 14):
        direct.append({"h": h, "n": len(Xd), "intercept": float(mh.intercept_), "coef": mh.coef_.tolist()})
fixtures["lagFeatures"]["direct"] = direct
fixtures["lagFeatures"]["directForecast"] = direct_fc

# TimeSeriesSplit: expanding, with a gap and a fixed test size, and sliding (max_train_size)
tss = lambda **kw: [{"train": tr.tolist(), "test": te.tolist()} for tr, te in TimeSeriesSplit(**kw).split(np.zeros(30))]
fixtures["tsSplit"] = {
    "n": 30,
    "expanding": tss(n_splits=4),
    "gap": tss(n_splits=3, test_size=5, gap=2),
    "sliding": tss(n_splits=4, max_train_size=10),
}

# --- Neural networks ----------------------------------------------------------
from scipy.signal import correlate2d
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.neural_network._stochastic_optimizers import AdamOptimizer, SGDOptimizer

_INIT_QUEUE: list = []


class _FixedInit:
    """Take the initial weights from _INIT_QUEUE instead of Glorot sampling, so the TS engine
    can start from exactly the same network."""

    def _init_coef(self, fan_in, fan_out, dtype):
        W, b = _INIT_QUEUE.pop(0)
        assert W.shape == (fan_in, fan_out)
        return W.astype(dtype), b.astype(dtype)


class MLPCf(_FixedInit, MLPClassifier):
    pass


class MLPRg(_FixedInit, MLPRegressor):
    pass


def glorot(sizes, activation, nrng):
    factor = 2.0 if activation == "logistic" else 6.0
    out = []
    for fi, fo in zip(sizes[:-1], sizes[1:]):
        bound = np.sqrt(factor / (fi + fo))
        out.append((np.round(nrng.uniform(-bound, bound, (fi, fo)), 4), np.round(nrng.uniform(-bound, bound, fo), 4)))
    return out


def layers_json(coefs, intercepts):
    return [{"W": np.asarray(W).tolist(), "b": np.asarray(b).tolist()} for W, b in zip(coefs, intercepts)]


nrng = np.random.default_rng(77)
xor_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
xor_y = np.array([0, 1, 1, 0])
bx = blob_data([(0.0, 0.0), (2.0, 0.5), (1.0, 2.0)], 10, 0.5)
reg_x = np.round(np.linspace(-2, 2, 15), 3).reshape(-1, 1)
reg_y = np.round(np.sin(1.5 * reg_x[:, 0]) + 0.1 * nrng.normal(size=15), 3)
digits_json = json.loads((OUT.parent.parent.parent / "data/digits.json").read_text())
dig_X = np.array(digits_json["images"][:120]) / 16.0
dig_y = np.array(digits_json["labels"][:120])

mlp_cases = []
for name, X, y, hidden, act, kw, regress in [
    ("xor-tanh-sgd", xor_X, xor_y, (2,), "tanh", dict(solver="sgd", learning_rate_init=0.5, momentum=0.0), False),
    ("xor-relu-nesterov", xor_X, xor_y, (3,), "relu",
     dict(solver="sgd", learning_rate_init=0.1, momentum=0.9, nesterovs_momentum=True, alpha=0.001), False),
    ("xor-logistic-momentum", xor_X, xor_y, (2,), "logistic",
     dict(solver="sgd", learning_rate_init=0.8, momentum=0.5, nesterovs_momentum=False), False),
    ("xor-tanh-adam", xor_X, xor_y, (2,), "tanh", dict(solver="adam", learning_rate_init=0.05), False),
    ("xor-tanh-minibatch", xor_X, xor_y, (2,), "tanh",
     dict(solver="sgd", learning_rate_init=0.3, momentum=0.0, batch_size=3), False),
    ("blobs-softmax-adam", bx[0], bx[1], (4,), "tanh", dict(solver="adam", learning_rate_init=0.03, alpha=0.001), False),
    ("blobs-two-hidden", bx[0], bx[1], (4, 3), "relu", dict(solver="adam", learning_rate_init=0.02), False),
    ("sine-regression", reg_x, reg_y, (5,), "tanh", dict(solver="sgd", learning_rate_init=0.05, momentum=0.0), True),
    ("digits-relu-adam", dig_X, dig_y, (10,), "relu", dict(solver="adam", learning_rate_init=0.01, alpha=0.0001), False),
]:
    epochs = 15 if name.startswith("digits") else 40
    n_out = 1 if regress or len(set(y)) == 2 else len(set(y))
    sizes = [X.shape[1], *hidden, n_out]
    init = glorot(sizes, act, nrng)
    kw = {"alpha": 0.0, "batch_size": len(X), **kw}
    _INIT_QUEUE[:] = init
    cls = MLPRg if regress else MLPCf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = cls(hidden_layer_sizes=hidden, activation=act, max_iter=epochs, shuffle=False, tol=0.0,
                n_iter_no_change=epochs + 5, random_state=0, **kw).fit(X, y)
    case = {
        "name": name, "X": X.tolist(), "y": y.tolist(), "activation": act,
        "output": m.out_activation_, "epochs": epochs,
        "solver": kw["solver"], "learningRate": kw["learning_rate_init"], "alpha": kw["alpha"],
        "momentum": kw.get("momentum", 0.9), "nesterov": kw.get("nesterovs_momentum", True), "batchSize": kw["batch_size"],
        "init": layers_json([W for W, _ in init], [b for _, b in init]),
        "final": layers_json(m.coefs_, m.intercepts_), "lossCurve": list(map(float, m.loss_curve_)),
        "output0": (m.predict(X[:1]).tolist() if regress else m.predict_proba(X[:1])[0].tolist()),
    }
    if name.startswith("digits"):
        case.pop("X"); case.pop("y"); case["n"] = len(X)
    mlp_cases.append(case)
fixtures["mlp"] = mlp_cases

# Training and validation curves (deep-learning chapter): Adam on minibatches of 7 (the last one
# partial), the log loss of both splits after epoch k = a fresh fit with max_iter=k from the same start
cx = np.round(nrng.uniform(-1.5, 1.5, (45, 2)), 2)
cy = (cx[:, 1] - 0.4 * np.sin(2 * cx[:, 0]) + 0.4 * nrng.normal(size=45) > 0).astype(int)
cX_tr, cy_tr, cX_va, cy_va = cx[:25], cy[:25], cx[25:], cy[25:]
c_init = glorot([2, 6, 6, 1], "relu", nrng)
c_curve = []
for k in [1, 3, 8, 20, 40]:
    _INIT_QUEUE[:] = c_init
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = MLPCf(hidden_layer_sizes=(6, 6), activation="relu", solver="adam", learning_rate_init=0.02,
                  alpha=0.0, batch_size=7, max_iter=k, shuffle=False, tol=0.0, n_iter_no_change=k + 5,
                  random_state=0).fit(cX_tr, cy_tr)
    c_curve.append({"epoch": k, "train": float(log_loss(cy_tr, m.predict_proba(cX_tr))),
                    "val": float(log_loss(cy_va, m.predict_proba(cX_va)))})
fixtures["trainingCurves"] = {
    "Xtrain": cX_tr.tolist(), "ytrain": cy_tr.tolist(), "Xval": cX_va.tolist(), "yval": cy_va.tolist(),
    "learningRate": 0.02, "batchSize": 7, "init": layers_json([W for W, _ in c_init], [b for _, b in c_init]),
    "curve": c_curve,
}

# Conv layer (deep.ts): two input channels, three 3x3 filters, stride 1, as a sum of scipy
# cross-correlations over the channels; then 2x2 max pooling (PyTorch floors a leftover border)
cv_x = np.round(nrng.normal(size=(2, 7, 6)), 3)
cv_K = np.round(nrng.normal(size=(3, 2, 3, 3)), 3)
cv_b = np.round(nrng.normal(size=3), 3)
conv_out = {}
for mode in ["same", "valid"]:
    conv_out[mode] = np.array([sum(correlate2d(cv_x[c], cv_K[o, c], mode=mode) for c in range(2)) + cv_b[o]
                               for o in range(3)])
same = conv_out["same"]
pooled = same[:, :6, :6].reshape(3, 3, 2, 3, 2).max(axis=(2, 4))
fixtures["convLayer"] = {
    "x": cv_x.reshape(-1).tolist(), "inShape": [2, 7, 6], "K": cv_K.reshape(-1).tolist(), "b": cv_b.tolist(),
    "same": same.reshape(-1).tolist(), "valid": conv_out["valid"].reshape(-1).tolist(),
    "pooledSame": pooled.reshape(-1).tolist(),
}

# Distance embedding (embedding.ts): P(b | a) = softmax over j != a of -||e_a - e_j||^2, mean -log P
from scipy.linalg import orthogonal_procrustes
em_E = np.round(nrng.normal(size=(6, 2)), 3)
em_pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (3, 4), (4, 3), (3, 5), (5, 3), (4, 5), (1, 2), (2, 3)]
em_d = ((em_E[:, None, :] - em_E[None, :, :]) ** 2).sum(-1)
np.fill_diagonal(em_d, np.inf)
em_logp = -em_d - np.log(np.exp(-em_d).sum(1, keepdims=True))
em_target = np.round(nrng.normal(size=(6, 2)), 3)
A0, B0 = em_E - em_E.mean(0), em_target - em_target.mean(0)
em_R, _ = orthogonal_procrustes(A0, B0)
fixtures["embeddingMap"] = {
    "E": em_E.tolist(), "pairs": em_pairs, "loss": float(-np.mean([em_logp[a, b] for a, b in em_pairs])),
    "target": em_target.tolist(), "aligned": (A0 @ em_R + em_target.mean(0)).tolist(),
}

# Rosenblatt perceptron, one epoch at a time in data order (warm start via coef_init)
pX, py = blob_data([(0.0, 0.0), (2.5, 2.0)], 12, 0.8)
coef, icpt = np.array([[0.5, -1.0]]), np.array([0.3])
epochs_out = []
for _ in range(6):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pc = Perceptron(eta0=0.1, shuffle=False, max_iter=1, tol=None).fit(pX, py, coef_init=coef, intercept_init=icpt)
    coef, icpt = pc.coef_.copy(), pc.intercept_.copy()
    epochs_out.append({"weights": coef[0].tolist(), "intercept": float(icpt[0]),
                       "errors": int((pc.predict(pX) != py).sum())})
fixtures["perceptron"] = {"X": pX.tolist(), "y": py.tolist(), "eta": 0.1,
                          "start": {"weights": [0.5, -1.0], "intercept": 0.3}, "epochs": epochs_out}

# Optimisers on f(x, y) = (1 − x)² + 5 (y − x²)², with sklearn's own update rules
rosen = lambda p: (1 - p[0]) ** 2 + 5 * (p[1] - p[0] ** 2) ** 2
rosen_grad = lambda p: np.array([-2 * (1 - p[0]) - 20 * p[0] * (p[1] - p[0] ** 2), 10 * (p[1] - p[0] ** 2)])
opt_cases = []
for kind, make in [
    ("sgd", lambda ps: SGDOptimizer(ps, learning_rate_init=0.02, momentum=0.0)),
    ("momentum", lambda ps: SGDOptimizer(ps, learning_rate_init=0.01, momentum=0.9, nesterov=False)),
    ("nesterov", lambda ps: SGDOptimizer(ps, learning_rate_init=0.01, momentum=0.9, nesterov=True)),
    ("adam", lambda ps: AdamOptimizer(ps, learning_rate_init=0.1)),
]:
    p_ = np.array([-1.2, 1.0])
    opt = make([p_])
    path = [p_.tolist()]
    for _ in range(40):
        opt.update_params([p_], [rosen_grad(p_)])
        path.append(p_.tolist())
    cfg = {"kind": kind, "learningRate": opt.learning_rate_init}
    if kind in ("momentum", "nesterov"):
        cfg["momentum"] = 0.9
    opt_cases.append({"config": cfg, "path": path, "finalLoss": float(rosen(p_))})
fixtures["optimizers"] = {"start": [-1.2, 1.0], "steps": 40, "cases": opt_cases}

# Convolution (cross-correlation, as in CNNs), ReLU and 2×2 max pooling on one digit
img = np.array(digits_json["images"][0], dtype=float).reshape(14, 14)
kernels = {"edge": [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], "sobelX": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
           "blur": [[1 / 9] * 3] * 3}
pool = lambda a: a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2].reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).max(axis=(1, 3))
conv_cases = []
for kname, k in kernels.items():
    for mode in ("valid", "same"):
        fm = correlate2d(img, np.array(k, dtype=float), mode=mode)
        relu = np.maximum(fm, 0)
        conv_cases.append({"kernel": kname, "mode": mode, "map": fm.tolist(), "pooled": pool(relu).tolist()})
fixtures["conv"] = {"image": img.tolist(), "kernels": kernels, "cases": conv_cases}

# Two kernels, each with ReLU, summed (the second layer): output, MSE to |sobelX ⋆ x| and its gradient,
# the gradient written as a correlation of each image with the masked error map
sr_imgs = [np.array(digits_json["images"][i], dtype=float).reshape(14, 14) / 16 for i in range(3)]
sr_kernels = [np.array([[0.5, -0.2, 1.0], [-1.5, 0.3, 2.0], [-0.7, 0.1, 0.8]]),
              np.array([[1.0, 0.4, -1.2], [1.1, -0.6, -2.0], [0.9, 0.2, -0.5]])]
sobel_x = np.array(kernels["sobelX"], dtype=float)
sr_targets = [np.abs(correlate2d(x, sobel_x, mode="valid")) for x in sr_imgs]
sr_z = [[correlate2d(x, k, mode="valid") for k in sr_kernels] for x in sr_imgs]
sr_out = [sum(np.maximum(z, 0) for z in zs) for zs in sr_z]
sr_n = sum(o.size for o in sr_out)
sr_mse = sum(((o - t) ** 2).sum() for o, t in zip(sr_out, sr_targets)) / sr_n
sr_grads = [sum(correlate2d(x, 2 * (o - t) * (zs[m] > 0), mode="valid")
                for x, o, t, zs in zip(sr_imgs, sr_out, sr_targets, sr_z)) / sr_n for m in range(2)]
fixtures["sumOfRelus"] = {
    "images": [x.tolist() for x in sr_imgs], "kernels": [k.tolist() for k in sr_kernels],
    "targets": [t.tolist() for t in sr_targets], "out0": sr_out[0].tolist(),
    "mse": float(sr_mse), "grads": [g.tolist() for g in sr_grads],
}

# --- Data & features ------------------------------------------------------------
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

frng = np.random.default_rng(88)
# Min-max scaling, fitted on one set and applied to another
Xs = np.round(frng.uniform([20, 0.5], [130, 15], (12, 2)), 1)
Xs2 = np.round(frng.uniform([10, 0], [150, 20], (5, 2)), 1)
mm = MinMaxScaler().fit(Xs)
# KNN regression, leave-one-out (continuous features, so no distance ties)
Xk = frng.uniform(0, 10, (25, 2))
yk = np.round(3 * Xk[:, 0] - 2 * Xk[:, 1] + frng.normal(0, 1, 25), 3)
knn_reg = [{"k": k, "pred": cross_val_predict(KNeighborsRegressor(n_neighbors=k), Xk, yk, cv=LeaveOneOut()).tolist()}
           for k in (1, 3, 5)]
# Plain gradient descent on raw features (numpy loop; sklearn has no full-batch GD regressor)
Xg = np.round(frng.uniform([20, 0.5], [130, 15], (15, 2)), 1)
yg = np.round(300 + 9 * Xg[:, 0] - 60 * Xg[:, 1] + frng.normal(0, 50, 15))
A = np.column_stack([np.ones(len(Xg)), Xg])
gd_cases = []
for lr in (1e-4, 1.5e-4):
    th = np.array([100.0, 5.0, 0.0])
    path = [th.tolist()]
    for _ in range(30):
        th = th - lr * (-2 / len(Xg)) * A.T @ (yg - A @ th)
        path.append(th.tolist())
    gd_cases.append({"learningRate": lr, "path": path})
max_lr = 2 / np.linalg.eigvalsh(2 / len(Xg) * A.T @ A).max()
# One-hot encoding: with every category next to the intercept, LinearRegression returns the min-norm fit
cats = ["Harbour", "Hillside", "Market", "Station"]
dist_ = frng.choice(cats, 24)
size_ = np.round(frng.uniform(30, 110, 24))
prem = {"Harbour": 180, "Hillside": 380, "Market": 0, "Station": -120}
rent_ = np.round(350 + 10 * size_ + np.array([prem[c] for c in dist_]) + frng.normal(0, 60, 24))
onehot_cases = []
for drop in (None, "first"):
    enc = OneHotEncoder(categories=[cats], drop=drop, sparse_output=False).fit(dist_.reshape(-1, 1))
    Z = enc.transform(dist_.reshape(-1, 1))
    lr_ = LinearRegression().fit(np.column_stack([size_, Z]), rent_)
    onehot_cases.append({"drop": drop or "none", "names": enc.get_feature_names_out(["d"]).tolist(), "Z": Z.tolist(),
                         "coef": lr_.coef_.tolist(), "intercept": float(lr_.intercept_)})
# Polynomial features: names and values, and a binary column whose square duplicates it
Xp3 = np.round(frng.uniform(-2, 2, (4, 3)), 2)
poly_cases = []
for deg, io, bias in [(2, False, True), (3, False, False), (3, True, False), (2, True, True)]:
    pf = PolynomialFeatures(degree=deg, interaction_only=io, include_bias=bias).fit(Xp3)
    poly_cases.append({"degree": deg, "interactionOnly": io, "includeBias": bias,
                       "names": pf.get_feature_names_out(["a", "b", "c"]).tolist(), "Z": pf.transform(Xp3).tolist()})
tb = np.round(frng.uniform(0, 35, 30) * 2) / 2
wb = (frng.uniform(0, 1, 30) < 0.4).astype(float)
yb = np.round(30 + 9 * tb - 0.22 * tb**2 + wb * 2.4 * (tb - 10) + frng.normal(0, 10, 30))
pf2 = PolynomialFeatures(degree=2, include_bias=False)
Zb = pf2.fit_transform(np.column_stack([tb, wb]))
lrb = LinearRegression().fit(Zb, yb)
# Forward selection by 5-fold CV MSE
Xf = np.round(frng.uniform(0, 10, (30, 6)), 2)
yf = np.round(5 + 3 * Xf[:, 0] - 2 * Xf[:, 2] + 1.0 * Xf[:, 4] + frng.normal(0, 3, 30), 2)
sfs_masks = []
for kk in range(1, 6):
    sfs = SequentialFeatureSelector(LinearRegression(), n_features_to_select=kk, direction="forward",
                                    scoring="neg_mean_squared_error", cv=KFold(5)).fit(Xf, yf)
    sfs_masks.append(np.flatnonzero(sfs.get_support()).tolist())
cv_all = -cross_val_score(LinearRegression(), Xf, yf, cv=KFold(5), scoring="neg_mean_squared_error").mean()
cv_024 = -cross_val_score(LinearRegression(), Xf[:, [0, 2, 4]], yf, cv=KFold(5), scoring="neg_mean_squared_error").mean()
# Target encoding of a continuous target: fit, transform (unseen -> mean) and cross-fitting with KFold(5).
# Own generator, so the draws above stay unchanged. Whole-number targets: target_type must be given.
from sklearn.preprocessing import TargetEncoder
trng = np.random.default_rng(89)
te_cats = [f"c{k}" for k in range(12)]
te_w = 1 / np.arange(1, 13); te_w /= te_w.sum()
te_x = trng.choice(te_cats, 37, p=te_w)
te_y = np.round(50 + np.array([int(c[1:]) * 4 for c in te_x]) + trng.normal(0, 8, 37))
te_new = np.array(["c0", "c3", "c11", "zz"])
te_cases = []
for sm in (0.0, 3.5, "auto"):
    enc = TargetEncoder(smooth=sm, cv=KFold(5), target_type="continuous").fit(te_x.reshape(-1, 1), te_y)
    cross = TargetEncoder(smooth=sm, cv=KFold(5), target_type="continuous").fit_transform(te_x.reshape(-1, 1), te_y)
    te_cases.append({"smooth": sm, "categories": enc.categories_[0].tolist(), "encodings": enc.encodings_[0].tolist(),
                     "mean": float(enc.target_mean_), "new": enc.transform(te_new.reshape(-1, 1))[:, 0].tolist(),
                     "crossFit": cross[:, 0].tolist()})
# One-hot with handle_unknown='ignore' next to a numeric column: test predictions for an unseen category
oh_ign = OneHotEncoder(categories=[cats[:3]], handle_unknown="ignore", sparse_output=False)
Z_ign = oh_ign.fit_transform(dist_[np.isin(dist_, cats[:3])].reshape(-1, 1))
keep = np.isin(dist_, cats[:3])
lr_ign = LinearRegression().fit(np.column_stack([size_[keep], Z_ign]), rent_[keep])
pred_ign = lr_ign.predict(np.column_stack([[50.0, 80.0], oh_ign.transform(np.array([["Station"], ["Harbour"]]))]))
# Rare categories grouped by OneHotEncoder(min_frequency=k): names, columns, and a category that is unknown
inf_cats = ["A", "B", "C", "D", "E"]
inf_x = np.array(list("BBBCCDDDDAEB"))
inf_cases = []
for k in (2, 3):
    enc = OneHotEncoder(categories=[inf_cats], min_frequency=k, sparse_output=False).fit(inf_x.reshape(-1, 1))
    inf_cases.append({"minFrequency": k, "names": enc.get_feature_names_out(["e"]).tolist(),
                      "Z": enc.transform(inf_x.reshape(-1, 1)).tolist()})
# Fitted with categories='auto' and each handle_unknown mode: columns and the rows of new values
inf_new = np.array(["B", "Z", "A"]).reshape(-1, 1)
inf_auto = []
for k in (1, 2):
    for hu in ("error", "ignore", "infrequent_if_exist"):
        enc = OneHotEncoder(min_frequency=k, handle_unknown=hu, sparse_output=False).fit(inf_x.reshape(-1, 1))
        try:
            Znew = enc.transform(inf_new).tolist()
        except ValueError:
            Znew = None
        inf_auto.append({"minFrequency": k, "handleUnknown": hu, "names": enc.get_feature_names_out(["e"]).tolist(),
                         "Znew": Znew})
fixtures["features"] = {
    "minmax": {"X": Xs.tolist(), "Z": mm.transform(Xs).tolist(), "X2": Xs2.tolist(), "Z2": mm.transform(Xs2).tolist()},
    "knnReg": {"X": Xk.tolist(), "y": yk.tolist(), "cases": knn_reg},
    "gd": {"X": Xg.tolist(), "y": yg.tolist(), "start": [100.0, 5.0, 0.0], "cases": gd_cases, "maxLearningRate": float(max_lr)},
    "onehot": {"categories": cats, "district": dist_.tolist(), "size": size_.tolist(), "rent": rent_.tolist(), "cases": onehot_cases},
    "poly": {"X": Xp3.tolist(), "cases": poly_cases},
    "polyBinary": {"temp": tb.tolist(), "weekend": wb.tolist(), "y": yb.tolist(), "names": pf2.get_feature_names_out(["t", "w"]).tolist(),
                   "coef": lrb.coef_.tolist(), "intercept": float(lrb.intercept_)},
    "selection": {"X": Xf.tolist(), "y": yf.tolist(), "masks": sfs_masks, "cvAll": float(cv_all), "cv024": float(cv_024)},
    "infrequent": {"categories": inf_cats, "x": inf_x.tolist(), "cases": inf_cases, "new": inf_new.ravel().tolist(), "auto": inf_auto},
    "target": {"x": te_x.tolist(), "y": te_y.tolist(), "new": te_new.tolist(), "cases": te_cases},
    "onehotIgnore": {"categories": cats[:3], "keep": keep.tolist(), "newSize": [50.0, 80.0], "newDistrict": ["Station", "Harbour"],
                     "pred": pred_ign.tolist()},
}

# k-NN with features in very different units (cm and g), raw and inside a StandardScaler pipeline.
# Own generator, appended last, so the random draws above stay unchanged.
from sklearn.model_selection import LeaveOneOut as _LOO, cross_val_score as _cvs
from sklearn.neighbors import KNeighborsClassifier as _KNN
from sklearn.pipeline import make_pipeline as _pipe
urng = np.random.default_rng(97)
_centres = [(9, 70), (13, 125), (14.5, 72)]
Xu = np.vstack([np.column_stack([np.round(urng.normal(w, 1.1, 18), 1), np.round(urng.normal(g, 22, 18))])
                for w, g in _centres])
yu = np.repeat([0, 1, 2], 18)
qu = np.column_stack([np.round(urng.uniform(7, 16, 6), 1), np.round(urng.uniform(40, 160, 6))])
knn_units = {"X": Xu.tolist(), "y": yu.tolist(), "queries": qu.tolist(), "cases": []}
for k in [1, 5, 15]:
    raw = _KNN(n_neighbors=k)
    scaled = _pipe(StandardScaler(), _KNN(n_neighbors=k)).fit(Xu, yu)
    knn_units["cases"].append({
        "k": k,
        "looRaw": float(_cvs(raw, Xu, yu, cv=_LOO()).mean()),
        "looScaled": float(_cvs(_pipe(StandardScaler(), _KNN(n_neighbors=k)), Xu, yu, cv=_LOO()).mean()),
        "predRaw": raw.fit(Xu, yu).predict(qu).tolist(),
        "predScaled": scaled.predict(qu).tolist(),
    })
fixtures["knnUnits"] = knn_units

# Gaussian naive Bayes vs. QDA on two correlated classes (tilted clouds); the loss of manual bells.
# Own generator, appended last, so the random draws above stay unchanged.
from scipy.stats import multivariate_normal as _mvn, norm as _norm
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as _QDA
srng = np.random.default_rng(303)
_len = np.concatenate([srng.normal(40, 6, 25), srng.normal(48, 8, 25)])
Xs = np.round(np.column_stack([_len, np.where(np.arange(50) < 25, 0.8, 0.55) * _len + srng.normal(0, 2.2, 50)]), 1)
ys = np.repeat([0, 1], 25)
qs = np.round(np.column_stack([srng.uniform(25, 65, 6), srng.uniform(15, 45, 6)]), 1)
_g = GaussianNB().fit(Xs, ys)
_nll = lambda means, var: float(-np.mean([_norm.logpdf(Xs[i], means[ys[i]], np.sqrt(var[ys[i]])).sum() for i in range(len(ys))]))
_manual = {"means": [[38.0, 30.0], [50.0, 28.0]], "variances": [[25.0, 16.0], [49.0, 25.0]]}
_q = _QDA(store_covariance=True).fit(Xs, ys)
fixtures["nbShells"] = {
    "X": Xs.tolist(), "y": ys.tolist(), "queries": qs.tolist(),
    "means": _g.theta_.tolist(), "variances": _g.var_.tolist(), "nll": _nll(_g.theta_, _g.var_),
    "manual": {**_manual, "nll": _nll(np.array(_manual["means"]), np.array(_manual["variances"]))},
    "qdaMeans": _q.means_.tolist(), "qdaCov": [c.tolist() for c in _q.covariance_],
    "qdaProba": _q.predict_proba(qs).tolist(),
    "mvnLogPdf": float(_mvn(_q.means_[0], _q.covariance_[0]).logpdf(qs[0])),
}

# Validation curve over the polynomial degree (1-12) with KFold(5): fold MSEs on training and
# test folds, up to the ill-conditioned degree 12. Own generator, appended last.
from sklearn.model_selection import validation_curve as _vc
vrng = np.random.default_rng(404)
u_vc = np.round(vrng.uniform(-1, 1, 30), 2)
y_vc = np.round(4.2 + 2.25 * u_vc**2 + vrng.normal(0, 0.35, 30), 2)
_degs = list(range(1, 13))
_tr, _te = _vc(make_pipeline(PolynomialFeatures(include_bias=False), LinearRegression()), u_vc.reshape(-1, 1), y_vc,
               param_name="polynomialfeatures__degree", param_range=_degs, cv=KFold(5),
               scoring="neg_mean_squared_error")
fixtures["cvDegree"] = {"u": u_vc.tolist(), "y": y_vc.tolist(), "degrees": _degs,
                        "trainMse": (-_tr).tolist(), "testMse": (-_te).tolist()}

# Time-ordered CV with a gap on "total of the next 7 days" targets: rows from day 13 on, features
# = totals of the last 7 days and of the 7 days before; target = total of the next 7 days. Fold MAEs
# of the recent average (mean of the last 5 training targets) and LinearRegression for gaps 0, 3, 6.
# Own generator, appended last.
wrng = np.random.default_rng(707)
_lvl = 180 + np.cumsum(wrng.normal(0, 3, 120))
y_wk = np.round(_lvl + np.tile([-28, -24, -14, -8, 14, 52, 8], 18)[:120] + wrng.normal(0, 2, 120))
_orig = np.arange(13, 120 - 7)
X_wk = np.array([[y_wk[t - 6:t + 1].sum(), y_wk[t - 13:t - 6].sum()] for t in _orig])
T_wk = np.array([y_wk[t + 1:t + 8].sum() for t in _orig])


def _wk_cv(gap):
    out = {"recent": [], "linear": [], "linearPred": []}
    for tr, te in TimeSeriesSplit(n_splits=4, test_size=7, gap=gap).split(X_wk):
        out["recent"].append(float(np.mean(np.abs(T_wk[te] - T_wk[tr][-5:].mean()))))
        pred = LinearRegression().fit(X_wk[tr], T_wk[tr]).predict(X_wk[te])
        out["linear"].append(float(np.mean(np.abs(T_wk[te] - pred))))
        out["linearPred"].append(pred.tolist())
    return out


fixtures["gapCv"] = {
    "y": y_wk.tolist(), "origins": _orig.tolist(), "X": X_wk.tolist(), "target": T_wk.tolist(),
    "folds": 4, "testSize": 7, "recentM": 5,
    "gaps": {str(g): _wk_cv(g) for g in (0, 3, 6)},
}

# Perceptron with features in very different units (g and a 0-10 score), raw and standardised.
# Epochs = the last epoch with an update (after it every sample is on its side). Own generator.
prng = np.random.default_rng(461)
Xp = np.vstack([np.column_stack([np.round(prng.normal(g, s_, 12)), np.round(prng.normal(c, 0.7, 12), 1)])
                for g, s_, c in [(65, 12, 3.2), (125, 18, 6.8)]])
yp = np.repeat([0, 1], 12)


def _pc_run(X, y, w, b, eta, max_epochs=20000):
    """sklearn's weights after max_epochs (no updates once separated) and the epochs it needed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        full = Perceptron(eta0=eta, shuffle=False, tol=None, max_iter=max_epochs).fit(
            X, y, coef_init=np.array([w]), intercept_init=np.array([b]))
        coef, icpt = np.array([w], float), np.array([b], float)
        for ep in range(1, max_epochs + 1):
            pc = Perceptron(eta0=eta, shuffle=False, tol=None, max_iter=1).fit(X, y, coef_init=coef, intercept_init=icpt)
            coef, icpt = pc.coef_.copy(), pc.intercept_.copy()
            if (pc.predict(X) == y).all():
                break
    return {"weights": full.coef_[0].tolist(), "intercept": float(full.intercept_[0]), "epochs": ep,
            "errors": int((full.predict(X) != y).sum())}


_ps = StandardScaler().fit(Xp)
Zp = _ps.transform(Xp)
fixtures["perceptronUnits"] = {"X": Xp.tolist(), "y": yp.tolist(), "mean": _ps.mean_.tolist(), "sd": _ps.scale_.tolist(),
                               "cases": []}
for eta, w, b in [(1.0, [0.0, 0.0], 0.0), (0.1, [0.0, 1.0], -1.2)]:
    # the start line is given in standardised units; raw units get the same line
    wr = (np.array(w) / _ps.scale_).tolist()
    br = float(b - np.sum(np.array(w) * _ps.mean_ / _ps.scale_))
    fixtures["perceptronUnits"]["cases"].append({
        "eta": eta, "start": {"weights": w, "intercept": b},
        "raw": _pc_run(Xp, yp, wr, br, eta), "scaled": _pc_run(Zp, yp, w, b, eta)})

# Backprop through a deeper chain (2-2-2-1) on one sample, sigmoid vs ReLU hidden units:
# sklearn's own _backprop with the module's start weights
_chain_v = [0.6, 0.4, 0.8, -0.2, 0.1, -0.1, 0.9, 0.7, -0.5, 0.6, 0.1, 0.2, 0.8, -0.7, 0.1]
_chain_x, _chain_t = np.array([[1.0, 0.5]]), np.array([[1.0]])
fixtures["backpropChain"] = {"x": _chain_x[0].tolist(), "t": 1.0, "v": _chain_v, "cases": []}
for act in ["logistic", "relu"]:
    m = MLPCf(hidden_layer_sizes=(2, 2), activation=act, alpha=0.0)
    m.coefs_ = [np.array(_chain_v[0:4]).reshape(2, 2), np.array(_chain_v[6:10]).reshape(2, 2),
                np.array(_chain_v[12:14]).reshape(2, 1)]
    m.intercepts_ = [np.array(_chain_v[4:6]), np.array(_chain_v[10:12]), np.array(_chain_v[14:15])]
    m.n_layers_, m.n_outputs_, m.out_activation_ = 4, 1, "logistic"
    cg = [np.empty_like(c) for c in m.coefs_]
    ig = [np.empty_like(c) for c in m.intercepts_]
    loss, cg, ig = m._backprop(_chain_x, _chain_t, None, [_chain_x, None, None, None], [None] * 3, cg, ig)
    fixtures["backpropChain"]["cases"].append(
        {"activation": act, "loss": float(loss), "grads": layers_json(cg, ig)})

# --- Explainability & fairness ----------------------------------------------------------------
from itertools import permutations as _orders

from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import confusion_matrix

erng = np.random.default_rng(808)
_ne = 80
Xe = np.column_stack([
    np.round(erng.uniform(20, 90, _ne)),        # strong
    np.round(erng.uniform(0, 60, _ne)),         # strong
    np.round(erng.uniform(0, 20, _ne)),         # weak
    erng.integers(1, 5, _ne).astype(float),     # few distinct values
    np.round(erng.uniform(1000, 9999, _ne)),    # pure noise, nearly every value distinct
])
_ze = 0.08 * (Xe[:, 0] - 55) - 0.09 * (Xe[:, 1] - 30) + 0.1 * (Xe[:, 2] - 10)
ye = (erng.uniform(0, 1, _ne) < 1 / (1 + np.exp(-_ze))).astype(int)
Xe_test, ye_test = Xe[60:], ye[60:]
Xe, ye = Xe[:60], ye[:60]

# A fully grown tree is not compared: its deep splits are ties between equally good
# candidates, so even sklearn's own tree changes with random_state.
# Permutation importance of a depth-3 tree on held-out rows, accuracy. sklearn shuffles one
# index array in place every repeat and applies it to the already shuffled column, so the
# ordering relative to the original column is the running composition, dumped here.
_tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xe, ye)
_pi = permutation_importance(_tree, Xe_test, ye_test, scoring="accuracy", n_repeats=4, random_state=0)
_rs = np.random.RandomState(np.random.RandomState(0).randint(np.iinfo(np.int32).max + 1))
_idx, _eff, _perms = np.arange(len(ye_test)), np.arange(len(ye_test)), []
for _ in range(4):
    _rs.shuffle(_idx)
    _eff = _eff[_idx]
    _perms.append(_eff.tolist())

_gb = GradientBoostingClassifier(n_estimators=20, learning_rate=0.1, max_depth=2, random_state=0).fit(Xe, ye)
_pd = {}
for f, res in [(0, 10), (3, 10)]:
    r = partial_dependence(_gb, Xe, [f], kind="both", method="brute", grid_resolution=res)
    _pd[str(f)] = {"resolution": res, "grid": r["grid_values"][0].tolist(),
                   "average": r["average"][0].tolist(), "ice": r["individual"][0].tolist()}


def _shapley_by_orders(f, x, bg):
    """Average over all orders of the change when a feature joins (independent of the TS code)."""
    p = len(x)
    def v(S):
        Z = bg.copy()
        Z[:, list(S)] = x[list(S)]
        return f(Z).mean()
    phi = np.zeros(p)
    orders = list(_orders(range(p)))
    for o in orders:
        for k, j in enumerate(o):
            phi[j] += v(o[: k + 1]) - v(o[:k])
    return {"base": float(v(())), "prediction": float(v(tuple(range(p)))), "values": (phi / len(orders)).tolist()}


_gbp = lambda Z: _gb.predict_proba(Z)[:, 1]
_g = erng.integers(0, 3, 50)
_yt = erng.integers(0, 2, 50)
_yp = np.where(erng.uniform(0, 1, 50) < 0.6 + 0.1 * _g, _yt, 1 - _yt)
_rates = []
for g in range(3):
    tn, fp, fn, tp = confusion_matrix(_yt[_g == g], _yp[_g == g], labels=[0, 1]).ravel()
    n = tn + fp + fn + tp
    _rates.append({"n": int(n), "baseRate": (tp + fn) / n, "selectionRate": (tp + fp) / n,
                   "tpr": tp / (tp + fn), "fpr": fp / (fp + tn), "precision": tp / (tp + fp)})
# Drop-column importance with an unpenalised logistic regression: boosting would tie between
# equally good splits once a column is gone, and logistic refits are deterministic.
def _neg_ll_logistic(cols):
    m = LogisticRegression(alpha=0.0, tol=1e-12, max_iter=100_000).fit(Xe[:, cols], ye)
    return -log_loss(ye_test, m.predict_proba(Xe_test[:, cols])[:, 1])


_drop_base = _neg_ll_logistic(list(range(Xe.shape[1])))
_drop_scores = [_neg_ll_logistic([k for k in range(Xe.shape[1]) if k != j]) for j in range(Xe.shape[1])]
fixtures["explain"] = {
    "X": Xe.tolist(), "y": ye.tolist(), "Xtest": Xe_test.tolist(), "ytest": ye_test.tolist(),
    "permutation": {"maxDepth": 3, "permutations": _perms, "baseline": float(_tree.score(Xe_test, ye_test)),
                    "importances": _pi["importances"].tolist(), "mean": _pi["importances_mean"].tolist(),
                    "std": _pi["importances_std"].tolist()},
    "mdi": {"tree3": _tree.feature_importances_.tolist(), "boosting": _gb.feature_importances_.tolist()},
    "boosting": {"nStages": 20, "learningRate": 0.1, "maxDepth": 2},
    # min_samples_leaf keeps small nodes from tying between features (the chapter model uses 10)
    "boostingLeaf": {"minSamplesLeaf": 5, "proba": GradientBoostingClassifier(
        n_estimators=20, learning_rate=0.1, max_depth=2, min_samples_leaf=5, random_state=0
    ).fit(Xe, ye).predict_proba(Xe_test)[:, 1].tolist()},
    # drop-column importance: logistic refits without each column, scored by negative log loss
    "dropColumn": {"baseline": float(_drop_base), "scores": [float(v) for v in _drop_scores],
                   "importances": [float(_drop_base - v) for v in _drop_scores]},
    "pd": _pd,
    "shapley": {"background": Xe[:12].tolist(),
                "rows": [_shapley_by_orders(_gbp, Xe_test[i], Xe[:12]) | {"x": Xe_test[i].tolist()} for i in [0, 5]]},
    "groups": {"group": _g.tolist(), "y": _yt.tolist(), "pred": _yp.tolist(),
               "rates": [{k: float(v) for k, v in r.items()} for r in _rates]},
}

# --- Clustering playground: mean shift and spectral clustering (own generator) ------
from sklearn.cluster import MeanShift, SpectralClustering, estimate_bandwidth
from sklearn.datasets import make_blobs as _blobs_pg, make_moons as _moons_pg
from sklearn.manifold import spectral_embedding
from sklearn.neighbors import kneighbors_graph

prng = np.random.default_rng(404)
Xms, _ = _blobs_pg(60, centers=[[2, 2], [6, 3], [4, 7]], cluster_std=0.8, random_state=4)
Xms = np.round(np.vstack([Xms, prng.uniform(0, 8, (6, 2))]), 2)
ms_cases = []
for bw in [0.8, 1.5, 3.0]:
    m = MeanShift(bandwidth=bw).fit(Xms)
    ms_cases.append({"bandwidth": bw, "centers": m.cluster_centers_.tolist(), "labels": m.labels_.tolist()})
fixtures["meanShift"] = {
    "X": Xms.tolist(),
    "cases": ms_cases,
    "estimate": {str(q): float(estimate_bandwidth(Xms, quantile=q)) for q in [0.2, 0.3]},
}

# Spectral clustering on unrounded moons (no tied neighbour distances); the graph is connected
Xsp, _ = _moons_pg(70, noise=0.06, random_state=8)
Asp = kneighbors_graph(Xsp, 8, include_self=True)
Asp = 0.5 * (Asp + Asp.T)
emb = spectral_embedding(Asp, n_components=3, drop_first=False, random_state=0)
sp_cases = []
for k, nn in [(2, 8), (3, 8), (2, 5)]:
    sc = SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=nn, random_state=0).fit(Xsp)
    sp_cases.append({"k": k, "nNeighbors": nn, "labels": sc.labels_.tolist()})
fixtures["spectral"] = {
    "X": Xsp.tolist(),
    "affinity8": Asp.toarray().tolist(),
    "embedding3": emb.T.tolist(),
    "cases": sp_cases,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
# --- Distance measures: pairwise distances and leave-one-out KNN regression per metric -------
from sklearn.metrics import pairwise_distances

drng = np.random.default_rng(36)
Xd = drng.normal(0, 1, (24, 3))
Qd = drng.normal(0, 1, (5, 3))
yd = np.round(2 * Xd[:, 0] - Xd[:, 1] + drng.normal(0, 0.5, 24), 3)
_dist_specs = [("euclidean", None), ("manhattan", None), ("chebyshev", None), ("minkowski", 3), ("minkowski", 1.5),
               ("cosine", None)]
_dist_cases = []
for m, pp in _dist_specs:
    kw = {"metric": m} if pp is None else {"metric": m, "p": pp}
    pred = cross_val_predict(KNeighborsRegressor(n_neighbors=4, **kw), Xd, yd, cv=LeaveOneOut())
    _dist_cases.append({"metric": m, "p": pp, "D": pairwise_distances(Qd, Xd, **kw).tolist(), "looPred": pred.tolist()})
fixtures["distances"] = {"X": Xd.tolist(), "queries": Qd.tolist(), "y": yd.tolist(), "k": 4, "cases": _dist_cases}

# --- Scalers and transformers on one skewed column ----------------------------------------
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, RobustScaler

srng = np.random.default_rng(53)
# Integers, so the column has ties; three outliers; new values below, inside and beyond the range
xs = np.concatenate([np.round(np.exp(srng.normal(np.log(42), 0.45, 37))), [265.0, 410.0, 780.0]])
xs_new = np.array([0.5, 10.0, 17.0, 41.5, 42.0, 100.0, 780.0, 900.0])
xs_mixed = np.round(srng.normal(1.0, 2.0, 30) ** 3, 2)  # negative and positive, skewed both ways
_c = lambda v: v.reshape(-1, 1)
_t = lambda m, v: m.transform(_c(v)).ravel().tolist()
_sc_cases = []
for name, m in [("standard", StandardScaler()), ("minmax", MinMaxScaler()), ("robust", RobustScaler()),
                ("robust1090", RobustScaler(quantile_range=(10, 90))),
                ("quantileUniform", QuantileTransformer(n_quantiles=1000, subsample=None)),
                ("quantileNormal", QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=None)),
                ("quantileUniform10", QuantileTransformer(n_quantiles=10, subsample=None)),
                ("quantileNormal25", QuantileTransformer(n_quantiles=25, output_distribution="normal", subsample=None)),
                ("yeoJohnson", PowerTransformer()), ("boxCox", PowerTransformer(method="box-cox"))]:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(_c(xs))
    case = {"name": name, "Z": _t(m, xs), "Znew": _t(m, xs_new)}
    if isinstance(m, PowerTransformer):
        case["lambda"] = float(m.lambdas_[0])
    _sc_cases.append(case)
_pm = PowerTransformer().fit(_c(xs_mixed))
fixtures["scalers"] = {
    "x": xs.tolist(), "xNew": xs_new.tolist(), "cases": _sc_cases,
    "mixed": {"x": xs_mixed.tolist(), "lambda": float(_pm.lambdas_[0]), "Z": _t(_pm, xs_mixed)},
    "percentiles": {"q": [0, 10, 25, 50, 75, 90, 100], "v": np.percentile(xs, [0, 10, 25, 50, 75, 90, 100]).tolist()},
    "ppf": {"p": [1e-7, 0.001, 0.02425, 0.1, 0.3, 0.5, 0.7, 0.975, 0.999, 1 - 1e-7],
            "v": __import__("scipy").stats.norm.ppf([1e-7, 0.001, 0.02425, 0.1, 0.3, 0.5, 0.7, 0.975, 0.999, 1 - 1e-7]).tolist()},
}

# --- t-SNE (exact) ------------------------------------------------------------
from sklearn.manifold import TSNE
from sklearn.manifold._t_sne import _gradient_descent, _joint_probabilities, _kl_divergence
from scipy.spatial.distance import squareform as _sqf

_digits = json.loads((Path(__file__).resolve().parent.parent / "src/lib/data/digits.json").read_text())
_dX = np.array(_digits["images"], float)
_dy = np.array(_digits["labels"])
trng = np.random.default_rng(31)
_tsne_cases = []
for name, Xt, perp in [
    ("blobs", np.round(np.concatenate([trng.normal(c, 1.0, (8, 5)) for c in (0, 4, 8)]), 2), 5.0),
    ("digits", _dX[np.concatenate([np.where(_dy == c)[0][:6] for c in (0, 1, 7)])], 4.0),
]:
    n = len(Xt)
    D = pairwise_distances(Xt, squared=True)
    Pc = _joint_probabilities(D, perp, 0)
    Y = np.round(trng.normal(0, 3, (n, 2)), 2)
    kl, grad = _kl_divergence(Y.ravel(), Pc, 1, n, 2)
    init = np.round(1e-4 * trng.standard_normal((n, 2)), 8)
    # sklearn's own runs are chaotic: a 1e-10 change of the start moves the final map by tens of
    # units. So: the first 10 iterations exactly, a full run where the dynamics are stable
    # (learning rate 2 on the digits), and for the default settings only the final KL.
    first10 = _gradient_descent(_kl_divergence, init.ravel(), 0, 10, 50, 250, 0.5, 50.0, 0.01, 1e-7, 0,
                                kwargs={}, args=[Pc * 12, 1, n, 2])[0]
    runs = []
    for lr in (["auto", 2.0] if name == "digits" else ["auto"]):
        t = TSNE(perplexity=perp, method="exact", init=init, learning_rate=lr, max_iter=1000)
        E = t.fit_transform(Xt)
        runs.append({"learningRate": lr, "embedding": E.tolist(), "kl": float(t.kl_divergence_), "nIter": int(t.n_iter_)})
    _tsne_cases.append({
        "name": name, "X": Xt.tolist(), "perplexity": perp, "P": _sqf(Pc).tolist(),
        "Y": Y.tolist(), "kl": float(kl), "grad": grad.reshape(n, 2).tolist(), "init": init.tolist(), "first10": first10.reshape(n, 2).tolist(), "runs": runs,
    })
fixtures["tsne"] = _tsne_cases

# --- Feature hashing (FeatureHasher, murmurhash3_32) -----------------------------------------
from sklearn.feature_extraction import FeatureHasher
from sklearn.utils import murmurhash3_32 as _mm3

_hash_keys = ["", "a", "ab", "abc", "abcd", "street=S001", "street=S042", "street=S100", "district=Größe Straße",
              "hello world, this is longer"]
_hash_rows = [{"street": f"S{k:03d}"} for k in (1, 2, 3, 17, 42, 99)] + [{"street": "S005", "district": "Harbour"}]
fixtures["hashing"] = {
    "murmur": [{"key": k, "seed": sd, "h": int(_mm3(k, seed=sd))} for k in _hash_keys for sd in (0, 42)],
    "rows": _hash_rows,
    "cases": [{"nFeatures": nf, "alternateSign": alt,
               "X": FeatureHasher(n_features=nf, input_type="dict", alternate_sign=alt).transform(_hash_rows).toarray().tolist()}
              for nf in (4, 16, 1024) for alt in (True, False)],
}

# --- UMAP (umap-learn, classic layout) ----------------------------------------------------
# The graph and a, b are deterministic and compared exactly; the SGD uses numba's own random
# numbers, so for full runs only the nearest-neighbour agreement of the maps is compared.
import warnings as _w
import umap as _umap
from umap.umap_ import find_ab_params as _find_ab, fuzzy_simplicial_set as _fss, smooth_knn_dist as _skd

_ux = _dX[np.concatenate([np.where(_dy == c)[0][:8] for c in range(10)])]  # 80 digits
_uk = 10
_ud, _ui = NearestNeighbors(n_neighbors=_uk).fit(_ux).kneighbors(_ux)
_sig, _rho = _skd(_ud.astype(np.float32), float(_uk))
_G = _fss(_ux, _uk, np.random.RandomState(0), "euclidean", knn_indices=_ui, knn_dists=_ud.astype(np.float32))[0].tocoo()


def _nn_agree(E, y):
    D = ((E[:, None, :] - E[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return float((y[D.argmin(1)] == y).mean())


_umap_runs = []
with _w.catch_warnings():
    _w.simplefilter("ignore")
    for _nn, _md in [(15, 0.1), (5, 0.1), (50, 0.1), (15, 0.5)]:
        _agree = [_nn_agree(_umap.UMAP(n_neighbors=_nn, min_dist=_md, init="pca", random_state=s, compatibility_layout=True)
                            .fit_transform(_dX), _dy) for s in range(3)]
        _umap_runs.append({"nNeighbors": _nn, "minDist": _md, "agreement": _agree})
fixtures["umap"] = {
    # X: the first 8 digits of each class in digits.json (the test picks them the same way)
    "k": _uk, "indices": _ui.tolist(), "dists": _ud.tolist(), "sigma": _sig.tolist(), "rho": _rho.tolist(),
    "graph": [[int(i), int(j), float(w)] for i, j, w in sorted(zip(_G.row, _G.col, _G.data))],
    "ab": [{"minDist": m, "a": float(a), "b": float(b)} for m in (0.0, 0.05, 0.1, 0.25, 0.5, 0.8)
           for a, b in [_find_ab(1.0, m)]],
    "runs": _umap_runs,
}

# UMAP module: the 24 digits you arrange (the first 8 ones, fours and eights), their graphs, the
# fuzzy-set cross-entropy of a fixed map (q clipped to [1e-4, 1 - 1e-4], as the app does) and of
# umap-learn's own maps from random starts.
from scipy.optimize import minimize_scalar as _minsc

_hx = _dX[np.concatenate([np.where(_dy == c)[0][:8] for c in (1, 4, 8)])]
_hn = len(_hx)


def _hgraph(k):
    d, i = NearestNeighbors(n_neighbors=k).fit(_hx).kneighbors(_hx)
    return _fss(_hx, k, np.random.RandomState(0), "euclidean", knn_indices=i, knn_dists=d.astype(np.float32))[0]


def _hce(W, Y, a, b, scale=1.0):
    D2 = (scale ** 2) * ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    q = np.clip(1 / (1 + a * D2 ** b), 1e-4, 1 - 1e-4)
    iu = np.triu_indices(len(Y), 1)
    w, q = W[iu], q[iu]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(w > 0, w * np.log(w / q), 0.0)
        t2 = np.where(w < 1, (1 - w) * np.log((1 - w) / (1 - q)), 0.0)
    return float((t1 + t2).sum())


_hmap = np.array([[1.7 * (i % 6), 1.3 * (i // 6) + 0.2 * (i % 3)] for i in range(_hn)])
_hcases = []
for _k in (4, 5, 8):
    _W = _hgraph(_k).toarray()
    for _md in (0.0, 0.1, 0.5):
        _a, _b = _find_ab(1.0, _md)
        _best = _minsc(lambda lc: _hce(_W, _hmap, _a, _b, np.exp(lc)), bounds=(np.log(1e-3), np.log(1e3)), method="bounded",
                       options={"xatol": 1e-8})
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            _runs = []
            for _s in range(5):
                _E = _umap.UMAP(n_neighbors=_k, min_dist=_md, init="random", random_state=_s, n_epochs=500,
                                compatibility_layout=True).fit_transform(_hx).astype(float)
                _runs.append(_hce(_W, _E, _a, _b))
        _hcases.append({"k": _k, "minDist": _md, "ce": _hce(_W, _hmap, _a, _b),
                        "bestScale": float(np.exp(_best.x)), "bestCe": float(_best.fun), "umapCe": _runs})
_hG = _hgraph(5).tocoo()
fixtures["umapHand"] = {
    "map": _hmap.tolist(),
    "graph5": [[int(i), int(j), float(w)] for i, j, w in sorted(zip(_hG.row, _hG.col, _hG.data))],
    "cases": _hcases,
}

# --- Histogram gradient boosting with native categorical splits ------------------------------
from sklearn.ensemble import HistGradientBoostingRegressor as _HGB

_hr = np.random.default_rng(57)
_hcounts = [30, 25, 22, 18, 15, 12, 9, 6, 3]  # the last three have too little support (< 10)
_hcat = np.concatenate([np.full(c, k) for k, c in enumerate(_hcounts)])
_hprem = np.array([120, -80, 200, 0, -150, 60, 90, -40, 150], float)
_hsize = np.round(30 + 80 * _hr.random(_hcat.size))
_hy = np.round(300 + 8 * _hsize + _hprem[_hcat] + _hr.normal(0, 50, _hcat.size))
_hX = np.column_stack([_hsize, _hcat]).astype(float)
_hXt = np.column_stack([np.round(30 + 80 * _hr.random(40)), _hr.integers(0, 9, 40)]).astype(float)
_hgb_cases = []
for _cat in (False, True):
    for _opts in ({"max_leaf_nodes": 2}, {"max_leaf_nodes": 4}, {}, {"max_leaf_nodes": 8, "min_samples_leaf": 5, "l2_regularization": 1.0}):
        _m = _HGB(max_iter=50, categorical_features=[False, _cat], **_opts).fit(_hX, _hy)
        _st = list(_m.staged_predict(_hXt))
        # sklearn moves categorical columns to the front internally: map node features back
        _order = np.r_[np.flatnonzero(_m.is_categorical_), np.flatnonzero(~_m.is_categorical_)] if _cat else np.arange(2)
        _pred0 = _m._predictors[0][0]
        _tree0 = [({"feature": int(_order[nd["feature_idx"]]), "n": int(nd["count"]), "gain": float(nd["gain"]),
                    "leftCats": [k for k in range(9) if _pred0.raw_left_cat_bitsets[nd["bitset_idx"]][0] >> k & 1]}
                   if nd["is_categorical"] else
                   {"feature": int(_order[nd["feature_idx"]]), "n": int(nd["count"]), "gain": float(nd["gain"]),
                    "threshold": float(nd["num_threshold"])}) for nd in _pred0.nodes if not nd["is_leaf"]]
        _hgb_cases.append({"categorical": _cat, "maxLeafNodes": _opts.get("max_leaf_nodes", 31),
                           "minSamplesLeaf": _opts.get("min_samples_leaf", 20), "l2": _opts.get("l2_regularization", 0.0),
                           "baseline": float(_m._baseline_prediction.ravel()[0]), "tree0": _tree0,
                           "staged": {str(t): _st[t - 1].tolist() for t in (1, 2, 5, 20, 50)}})
fixtures["hgb"] = {"X": _hX.tolist(), "y": _hy.tolist(), "Xt": _hXt.tolist(), "cases": _hgb_cases}

# Bisecting k-means (divisive clustering): labels and inertia for 2…6 clusters. Enough restarts
# that every split is the best 2-means split; checked by requiring several seeds to agree.
from sklearn.cluster import BisectingKMeans

_brng = np.random.default_rng(31)
_bsets = [
    Xh,
    np.vstack([np.round(_brng.normal(c, s, (m, 2)), 2)
               for c, s, m in [((0, 0), 0.8, 15), ((5, 1), 1.2, 20), ((2, 6), 0.6, 10)]]),
    np.round(_brng.uniform(0, 10, (30, 2)), 2),
]
_bis = []
for _X in _bsets:
    _case = {"X": _X.tolist(), "k": {}}
    for _k in range(2, 7):
        _runs = [BisectingKMeans(n_clusters=_k, n_init=50, random_state=rs).fit(_X) for rs in range(5)]
        assert len({round(r.inertia_, 9) for r in _runs}) == 1, ("bisecting seeds disagree", _k)
        _case["k"][str(_k)] = {"labels": _runs[0].labels_.tolist(), "inertia": float(_runs[0].inertia_)}
    _bis.append(_case)
fixtures["bisecting"] = _bis

# BIRCH: the CF tree (entries per node, leaf order, centres) and the labels after the global step.
# sklearn's Birch has no randomness; the engine repeats its arithmetic, so the trees match exactly.
# The last set is the app's lightning-strike stream (static/data/birch-strikes.csv).
import warnings as _warnings
from sklearn.cluster import Birch
from sklearn.exceptions import ConvergenceWarning as _ConvergenceWarning

_birng = np.random.default_rng(41)
_strikes = np.loadtxt(Path(__file__).resolve().parent.parent / "static/data/birch-strikes.csv", delimiter=",")
_birch_sets = [
    np.vstack([np.round(_birng.normal(c, s, (m, 2)), 2)
               for c, s, m in [((0, 0), 0.7, 40), ((4, 1), 1.0, 50), ((1, 5), 0.5, 30)]]),
    np.round(_birng.uniform(0, 10, (150, 2)), 2),
    _strikes[:, 1:],
]


def _cf_tree(node):
    return [{"n": int(sc.n_samples_), **({"child": _cf_tree(sc.child_)} if sc.child_ is not None else {})}
            for sc in node.subclusters_]


_birch = []
for _set, _X in enumerate(_birch_sets):
    for _T, _B in [(0.3, 3), (0.5, 3), (0.5, 5), (0.8, 4), (0.8, 50), (1.0, 2), (1.5, 50)]:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", _ConvergenceWarning)
            _m = Birch(threshold=_T, branching_factor=_B, n_clusters=3).fit(_X)
        _birch.append({
            "set": _set, "threshold": _T, "branchingFactor": _B,
            "tree": _cf_tree(_m.root_),
            "centres": _m.subcluster_centers_.tolist(),
            "counts": [int(sc.n_samples_) for leaf in _m._get_leaves() for sc in leaf.subclusters_],
            # the 2,000 strikes: group sizes only, to keep this file small
            **({"labels": _m.labels_.tolist()} if _set < 2 else {"groupSizes": np.bincount(_m.labels_).tolist()}),
        })
fixtures["birch"] = {"sets": [X.tolist() for X in _birch_sets[:2]], "cases": _birch}

# --- Baselines (DummyRegressor / DummyClassifier) --------------------------------
from scipy.stats import binom as _binom
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score as _acc, balanced_accuracy_score as _bacc, f1_score as _f1, mean_absolute_error as _mae

_brng = np.random.default_rng(3011)
_breg = []
for _n in (30, 17):
    _x = np.round(_brng.uniform(20, 130, _n), 0)
    _y = np.round(150 + 12 * _x + _brng.normal(0, 150, _n) + (_brng.exponential(300, _n) if _n == 17 else 0), 0)
    _X = _x.reshape(-1, 1)
    _mean = DummyRegressor(strategy="mean").fit(_X, _y)
    _med = DummyRegressor(strategy="median").fit(_X, _y)
    _lin = LinearRegression().fit(_X, _y)
    _c = 1000.0
    _breg.append({
        "x": _x.tolist(), "y": _y.tolist(),
        "mean": float(_mean.constant_[0][0]), "median": float(_med.constant_[0][0]),
        "c": _c, "mseC": float(mean_squared_error(_y, np.full(_n, _c))), "maeC": float(_mae(_y, np.full(_n, _c))),
        "r2C": float(r2_score(_y, np.full(_n, _c))),
        "mseMean": float(mean_squared_error(_y, _mean.predict(_X))), "maeMedian": float(_mae(_y, _med.predict(_X))),
        "r2Mean": float(r2_score(_y, _mean.predict(_X))), "r2Linear": float(r2_score(_y, _lin.predict(_X))),
        "linPred": _lin.predict(_X).tolist(),
    })

# fitted on a training split, scored on a test split: R² compares with the test mean
_srng = np.random.default_rng(3012)
_xs = np.round(_srng.uniform(0.5, 8, 40), 1)
_ys = np.round(14 + 2.5 * _xs + _srng.exponential(12, 40), 0)
_tr, _te = slice(0, 30), slice(30, 40)
_Xs = _xs.reshape(-1, 1)
_smean = DummyRegressor(strategy="mean").fit(_Xs[_tr], _ys[_tr])
_smed = DummyRegressor(strategy="median").fit(_Xs[_tr], _ys[_tr])
_slin = LinearRegression().fit(_Xs[_tr], _ys[_tr])
_bsplit = {
    "x": _xs.tolist(), "y": _ys.tolist(), "nTrain": 30,
    "mean": float(_smean.constant_[0][0]), "median": float(_smed.constant_[0][0]),
    "r2MeanTest": float(r2_score(_ys[_te], _smean.predict(_Xs[_te]))),
    "r2MedianTest": float(r2_score(_ys[_te], _smed.predict(_Xs[_te]))),
    "mseMeanTest": float(mean_squared_error(_ys[_te], _smean.predict(_Xs[_te]))),
    "maeMedianTest": float(_mae(_ys[_te], _smed.predict(_Xs[_te]))),
    "r2LinearTest": float(r2_score(_ys[_te], _slin.predict(_Xs[_te]))),
    "linPredTest": _slin.predict(_Xs[_te]).tolist(),
}

_bclf = []
for _npos, _nneg in [(20, 80), (7, 13), (12, 8)]:
    _y = np.r_[np.ones(_npos, int), np.zeros(_nneg, int)]
    _Xc = np.zeros((len(_y), 1))
    _case = {"nPos": _npos, "nNeg": _nneg, "fixed": {}, "expected": {}}
    for _name, _m in [("most_frequent", DummyClassifier(strategy="most_frequent")),
                      ("constant", DummyClassifier(strategy="constant", constant=1))]:
        _pred = _m.fit(_Xc, _y).predict(_Xc)
        _case["fixed"][_name] = {"accuracy": float(_acc(_y, _pred)), "balancedAccuracy": float(_bacc(_y, _pred)),
                                 "f1": float(_f1(_y, _pred, zero_division=0))}
    for _p in (0.5, _npos / (_npos + _nneg), 0.3):
        _tp = np.arange(_npos + 1)[:, None]
        _fp = np.arange(_nneg + 1)[None, :]
        _w = _binom.pmf(_tp, _npos, _p) * _binom.pmf(_fp, _nneg, _p)
        _case["expected"][str(_p)] = {"p": _p, "accuracy": float((_npos * _p + _nneg * (1 - _p)) / (_npos + _nneg)),
                                      "f1": float(np.sum(_w * 2 * _tp / (_tp + _fp + _npos)))}
    _bclf.append(_case)
# a random draw: sklearn's balanced accuracy on arbitrary predictions
_yb = _brng.integers(0, 2, 40)
_pb = _brng.integers(0, 2, 40)
fixtures["dummy"] = {"regression": _breg, "split": _bsplit, "classification": _bclf,
                         "draw": {"y": _yb.tolist(), "pred": _pb.tolist(), "balancedAccuracy": float(_bacc(_yb, _pb)),
                                  "f1": float(_f1(_yb, _pb)), "accuracy": float(_acc(_yb, _pb))}}


# --- Building new features: constructed columns scored by KFold(5) CV ---------------------------
from sklearn.model_selection import KFold as _KF, cross_val_score as _cvs
from sklearn.tree import DecisionTreeClassifier as _DTC, DecisionTreeRegressor as _DTR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

_cr = np.random.default_rng(91)
_cX = np.column_stack([np.round(1 + 4 * _cr.random(60), 1), np.round(1 + 4 * _cr.random(60), 1),
                       _cr.integers(1, 10, 60).astype(float)])
_cyc = (_cX[:, 0] - _cX[:, 1] + _cr.normal(0, 0.4, 60) > 0).astype(int)
# whole-number targets: sums then do not depend on the order, so exact ties between features are exact
_cyr = np.round(3 * _cX[:, 0] * _cX[:, 1] + _cr.normal(0, 2, 60))
_OPS = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}
_cands = []
for _a in range(3):
    for _b in range(_a + 1, 3):
        _cands += [(_a, "add", _b), (_a, "sub", _b), (_a, "mul", _b), (_a, "div", _b), (_b, "div", _a)]


def _cv_score(model, X, y, clf):
    sc = _cvs(model, X, y, cv=_KF(5), scoring="accuracy" if clf else "neg_root_mean_squared_error")
    return float(sc.mean() if clf else -sc.mean())


_construct = {"X": _cX.tolist(), "yClass": _cyc.tolist(), "yReg": _cyr.tolist(), "cases": []}
for _task, _y in (("classification", _cyc), ("regression", _cyr)):
    _clf = _task == "classification"
    for _kind, _depth in (("tree", 1), ("tree", 2), ("tree", 3), ("tree", 5), ("linear", None)):
        if _kind == "tree":
            _mk = lambda: (_DTC if _clf else _DTR)(max_depth=_depth, random_state=0)
        else:
            # the app's weak penalty (LOGISTIC_C = 1e4, i.e. alpha = 1e-4) on standardised columns
            _mk = lambda: (make_pipeline(StandardScaler(), LogisticRegression(alpha=1e-4, tol=1e-10, max_iter=10_000))
                           if _clf else LinearRegression())
        _trials = []
        for _a, _op, _b in _cands:
            _Xa = np.column_stack([_cX, _OPS[_op](_cX[:, _a], _cX[:, _b])])
            _trials.append({"a": _a, "op": _op, "b": _b, "cv": _cv_score(_mk(), _Xa, _y, _clf)})
        # a fit on the first 40 rows with the true construct, scored on the last 20
        _Xc = np.column_stack([_cX, _OPS["sub" if _clf else "mul"](_cX[:, 0], _cX[:, 1])])
        _m = _mk().fit(_Xc[:40], _y[:40])
        _pt = _m.predict(_Xc[40:])
        _test = float(np.mean(_pt == _y[40:])) if _clf else float(np.sqrt(np.mean((_pt - _y[40:]) ** 2)))
        _construct["cases"].append({"task": _task, "kind": _kind, "maxDepth": _depth,
                                    "raw": _cv_score(_mk(), _cX, _y, _clf), "trials": _trials, "test": _test})
# Trees on columns built from each other: many equally good splits, decided by sklearn's feature order
_tied = np.column_stack([_cX, _cX[:, 0], _cX[:, 0] + _cX[:, 1], np.round(_cX[:, 0] / _cX[:, 1], 3)])
_construct["tied"] = {"X": _tied.tolist(), "trees": []}
for _clf, _y in ((True, _cyc), (False, _cyr)):
    for _depth in (2, 4, None):
        _m = (_DTC if _clf else _DTR)(max_depth=_depth, random_state=0).fit(_tied, _y)
        _construct["tied"]["trees"].append({"classification": _clf, "maxDepth": "Infinity" if _depth is None else _depth,
                                            **tree_arrays(_m)})
fixtures["construct"] = _construct

OUT.write_text(json.dumps(fixtures, indent=1) + "\n")
print(f"wrote {OUT}")
