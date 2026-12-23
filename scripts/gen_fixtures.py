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

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(fixtures, indent=1) + "\n")
print(f"wrote {OUT}")
