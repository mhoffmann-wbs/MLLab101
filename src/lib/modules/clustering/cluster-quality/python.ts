export interface Params {
	/** The points as shown (km east, km north), after any dragging. */
	points: { x: number; y: number }[];
	/** Your grouping: the group of each point, 0-based. */
	groups: number[];
	/** Number of clusters K-Means gets. */
	k: number;
	/** 'm' multiplies every coordinate by 1000. */
	unit: 'km' | 'm';
}

const pair = (x: number, y: number) => `[${x}, ${y}]`;

export const python = ({ points, groups, k, unit }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_samples, silhouette_score)

# The points shown above (km east, km north) and your grouping
X = np.array([${points.map((p) => pair(p.x, p.y)).join(', ')}])${
	unit === 'm'
		? `
X = X * 1000  # in metres: same picture, other unit`
		: ''
}
yours = np.array(${JSON.stringify(groups)})


def inertia(X, labels):
    """Sum of squared distances of every point to the mean of its group."""
    return sum(((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum() for c in np.unique(labels))


def scores(name, labels):
    line = f"{name:<16} inertia {inertia(X, labels):12.2f}"
    if len(np.unique(labels)) > 1:  # the other three need at least two groups
        line += (f"   silhouette {silhouette_score(X, labels):5.2f}"
                 f"   Calinski-Harabasz {calinski_harabasz_score(X, labels):7.1f}"
                 f"   Davies-Bouldin {davies_bouldin_score(X, labels):5.2f}")
    print(line)


km = KMeans(n_clusters=${k}, n_init=50, random_state=0).fit(X)
scores("your grouping", yours)
scores(f"K-Means, k={km.n_clusters}", km.labels_)  # inertia here equals km.inertia_

# The same four scores for the best K-Means fit at each k
print()
for k in range(2, 11):
    labels = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X).labels_
    scores(f"K-Means, k={k}", labels)

${
	new Set(groups).size > 1
		? `# Silhouette diagram of your grouping: one bar per point, sorted within each group
s = silhouette_samples(X, yours)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.scatter(X[:, 0], X[:, 1], color=plt.cm.tab10(yours))
left.set_xlabel("${unit} east")
left.set_ylabel("${unit} north")
y = 0
for c in np.unique(yours):
    vals = np.sort(s[yours == c])
    right.barh(np.arange(y, y + len(vals)), vals, height=1.0, color=plt.cm.tab10(c))
    y += len(vals) + 2
right.axvline(s.mean(), color="black", linestyle="--", label=f"mean {s.mean():.2f}")
right.set_xlabel("silhouette")
right.set_yticks([])
right.legend()
plt.tight_layout()
plt.show()
`
		: `# (one group: no silhouette diagram)\n`
}`;

interface ExternalParams {
	points: { x: number; y: number }[];
	truth: number[];
	/** The grouping shown: yours or K-Means. */
	labels: number[];
	k: number;
}

export const pythonExternal = ({ points, truth, labels, k }: ExternalParams) => `import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             homogeneity_completeness_v_measure, normalized_mutual_info_score, rand_score)
from sklearn.metrics.cluster import contingency_matrix

# The 36 points shown above (km east, km north), their true group and the grouping shown
X = np.array([${points.map((p) => `[${p.x}, ${p.y}]`).join(', ')}])
truth = np.array(${JSON.stringify(truth)})
labels = np.array(${JSON.stringify(labels)})

def report(name, labels):
    h, c, _ = homogeneity_completeness_v_measure(truth, labels)
    print(f"{name}: Rand {rand_score(truth, labels):.2f}  ARI {adjusted_rand_score(truth, labels):.2f}  "
          f"NMI {normalized_mutual_info_score(truth, labels):.2f}  AMI {adjusted_mutual_info_score(truth, labels):.2f}  "
          f"homogeneity {h:.2f}  completeness {c:.2f}")

print(contingency_matrix(truth, labels))  # rows: true groups, columns: clusters
report("shown grouping", labels)
report(f"K-Means, k = ${k}", KMeans(${k}, n_init=50, random_state=0).fit_predict(X))

# Random labels: the Rand index and NMI rise with the number of clusters, ARI and AMI stay near 0
rng = np.random.default_rng(1)
for k_random in (2, 3, 6, 12):
    draws = [rng.integers(k_random, size=len(truth)) for _ in range(200)]
    print(f"random, {k_random:2d} clusters:",
          f"Rand {np.mean([rand_score(truth, d) for d in draws]):.2f}",
          f"NMI {np.mean([normalized_mutual_info_score(truth, d) for d in draws]):.2f}",
          f"ARI {np.mean([adjusted_rand_score(truth, d) for d in draws]):.2f}",
          f"AMI {np.mean([adjusted_mutual_info_score(truth, d) for d in draws]):.2f}")
`;

interface GapParams {
	points: { x: number; y: number }[];
	/** Number of reference sets. */
	B: number;
	/** Largest k tried. */
	kMax: number;
}

export const pythonGap = ({ points, B, kMax }: GapParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# The points shown above (km east, km north)
X = np.array([${points.map((p) => pair(p.x, p.y)).join(', ')}])
B, K_MAX = ${B}, ${kMax}


def mulberry32(seed):
    """The app's random numbers, so that you get the same reference sets.
    np.random.default_rng(0).uniform(lo, hi, X.shape) works just as well; the gaps then
    differ by a few hundredths."""
    a = seed

    def nxt():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = (a ^ (a >> 15)) * (a | 1) & 0xFFFFFFFF
        t ^= (t + ((t ^ (t >> 7)) * (t | 61) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    return nxt


# Reference sets: as many points, uniform in the box that holds the data
rand = mulberry32(0)
lo, hi = X.min(axis=0), X.max(axis=0)
refs = [np.array([[lo[j] + rand() * (hi[j] - lo[j]) for j in range(2)] for _ in X]) for _ in range(B)]

ks = np.arange(1, K_MAX + 1)
log_w = np.array([np.log(KMeans(k, n_init=50, random_state=0).fit(X).inertia_) for k in ks])
ref_log_w = np.array([[np.log(KMeans(k, n_init=10, random_state=0).fit(R).inertia_) for k in ks]
                      for R in refs])
gap = ref_log_w.mean(axis=0) - log_w
s = ref_log_w.std(axis=0) * np.sqrt(1 + 1 / B)

# The rule: the smallest k whose gap is not clearly beaten by the next one
chosen = K_MAX
for k in ks[:-1]:
    ok = gap[k - 1] >= gap[k] - s[k]
    print(f"k = {k}: gap {gap[k - 1]:5.2f} >= {gap[k]:5.2f} - {s[k]:.2f} = {gap[k] - s[k]:5.2f}?  {ok}")
    if ok:
        chosen = k
        break
print("the gap statistic picks k =", chosen, "| largest gap at k =", ks[gap.argmax()])

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
left.plot(ks, log_w, "o-", label="data")
left.plot(ks, ref_log_w.mean(axis=0), "o--", color="gray", label=f"mean of {B} reference sets")
left.set_xlabel("k")
left.set_ylabel("log W")
left.legend()
right.errorbar(ks, gap, yerr=s, fmt="o-", capsize=4, color="tab:orange")
right.axvline(chosen, color="black", linestyle=":", label=f"chosen k = {chosen}")
right.set_xlabel("k")
right.set_ylabel("gap")
right.legend()
plt.tight_layout()
plt.show()
`;

export type Method = 'kmeans' | 'ward' | 'single' | 'dbscan';

interface AcrossParams {
	points: { x: number; y: number }[];
	truth: number[];
	method: Method;
	k: number;
	eps: number;
	minSamples: number;
	noiseMode: 'drop' | 'cluster' | 'single';
}

const model = (method: Method, k: number, eps: number, minSamples: number) =>
	method === 'kmeans'
		? `KMeans(n_clusters=${k}, n_init=50, random_state=0)`
		: method === 'dbscan'
			? `DBSCAN(eps=${eps}, min_samples=${minSamples})`
			: `AgglomerativeClustering(n_clusters=${k}, linkage="${method}")`;

export const pythonAcross = ({
	points,
	truth,
	method,
	k,
	eps,
	minSamples,
	noiseMode
}: AcrossParams) => `import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

# The points shown above (km east, km north) and the groups they were drawn from
X = np.array([${points.map((p) => pair(p.x, p.y)).join(', ')}])
truth = np.array(${JSON.stringify(truth)})


def scored(X, labels, noise="${noiseMode}"):
    """The points and labels to score: noise points (label -1) left out ("drop"), kept as one
    cluster ("cluster", what you get by passing DBSCAN's labels as they are) or each alone."""
    if noise == "drop":
        keep = labels >= 0
        return X[keep], labels[keep]
    if noise == "single":
        labels = labels.copy()
        labels[labels < 0] = labels.max() + 1 + np.arange((labels < 0).sum())
    return X, labels


def report(name, labels, noise="${noiseMode}"):
    Xs, ls = scored(X, labels, noise)
    if len(set(ls)) < 2:
        print(f"{name:<34} needs two clusters")
        return
    print(f"{name:<34} silhouette {silhouette_score(Xs, ls):5.2f}   CH {calinski_harabasz_score(Xs, ls):6.1f}"
          f"   DB {davies_bouldin_score(Xs, ls):5.2f}   ARI vs truth {adjusted_rand_score(truth, labels):5.2f}")


# The clustering shown
labels = ${model(method, k, eps, minSamples)}.fit_predict(X)
print("clusters:", len(set(labels[labels >= 0])), "| noise points:", (labels == -1).sum())${
	method === 'dbscan'
		? `
for noise in ["drop", "cluster", "single"]:
    report(f"noise: {noise}", labels, noise)`
		: `
report("${{ kmeans: 'K-Means', ward: 'Ward', single: 'single linkage', dbscan: 'DBSCAN' }[method]}, k = ${k}", labels)`
}
report("true groups", truth)

# Each method tuned for the best silhouette
print()
for name, make in [("K-Means", lambda k: KMeans(n_clusters=k, n_init=50, random_state=0)),
                   ("Ward", lambda k: AgglomerativeClustering(n_clusters=k, linkage="ward")),
                   ("single linkage", lambda k: AgglomerativeClustering(n_clusters=k, linkage="single"))]:
    best = max(range(2, 7), key=lambda k: silhouette_score(X, make(k).fit_predict(X)))
    report(f"{name}, k = {best}", make(best).fit_predict(X), "cluster")

# DBSCAN: with the noise left out, the best silhouette comes with a lot of noise
grid = [(round(0.3 + 0.05 * i, 2), m) for i in range(25) for m in range(3, 9)]
for noise, cap in [("drop", 1.0), ("cluster", 1.0), ("drop", 0.1)]:
    best, best_s = None, -2
    for e, m in grid:
        lab = DBSCAN(eps=e, min_samples=m).fit_predict(X)
        Xs, ls = scored(X, lab, noise)
        if len(set(ls)) < 2 or (lab == -1).mean() > cap:
            continue
        s = silhouette_score(Xs, ls)
        if s > best_s + 1e-12:
            best, best_s = (e, m, lab), s
    e, m, lab = best
    report(f"DBSCAN {e}/{m}, {noise}, noise {(lab == -1).mean():.0%}", lab, noise)
`;
