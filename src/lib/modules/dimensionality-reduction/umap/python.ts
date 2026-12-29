import { loadDigitsPython } from '#lib/python/digits.ts';
import { HAND_CLASSES, PER_CLASS } from './setup.ts';

/**
 * The classic UMAP algorithm in NumPy, as in the app: umap-learn needs numba, which Pyodide does not
 * have. Needs numpy, scipy's curve_fit and sklearn's NearestNeighbors imported.
 */
const umapNumpy = `def fuzzy_graph(X, k):
    """UMAP's neighbour graph: weights of the k nearest neighbours (itself included), joined both ways."""
    n = len(X)
    dist, ind = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)  # itself first
    # rho = distance to the nearest neighbour, sigma so that the k - 1 weights sum to log2(k)
    rho, target_sum, sigma = dist[:, 1], np.log2(k), np.ones(n)
    for i in range(n):
        lo, hi = 0.0, np.inf
        for _ in range(64):
            psum = np.exp(-np.maximum(dist[i, 1:] - rho[i], 0) / sigma[i]).sum()
            if abs(psum - target_sum) < 1e-5:
                break
            if psum > target_sum:
                hi = sigma[i]
                sigma[i] = (lo + hi) / 2
            else:
                lo = sigma[i]
                sigma[i] = sigma[i] * 2 if hi == np.inf else (lo + hi) / 2
        sigma[i] = max(sigma[i], 1e-3 * dist[i].mean())
    W = np.zeros((n, n))
    W[np.repeat(np.arange(n), k - 1), ind[:, 1:].ravel()] = np.exp(
        -np.maximum(dist[:, 1:] - rho[:, None], 0) / sigma[:, None]).ravel()
    return W + W.T - W * W.T  # fuzzy union of both directions


def find_ab(min_dist):
    """a, b of the similarity on the map, 1 / (1 + a d^2b), fitted to min_dist."""
    x = np.linspace(0, 3, 300)
    (a, b), _ = curve_fit(lambda x, a, b: 1 / (1 + a * x ** (2 * b)), x,
                          np.where(x < min_dist, 1.0, np.exp(-(x - min_dist))))
    return a, b


def stretch(Y):
    """Every UMAP start is stretched to [0, 10] on both axes."""
    return 10 * (Y - Y.min(0)) / (Y.max(0) - Y.min(0))


def umap_layout(W, Y, a, b, n_epochs=500, seed=0):
    """SGD: pull the ends of every edge together, push each head away from 5 random points."""
    n, Y = len(W), Y.astype(float).copy()
    W = np.where(W < W.max() / n_epochs, 0, W)
    head, tail = np.nonzero(W)
    every = W.max() / W[head, tail]  # an edge is pulled once every 'every' epochs
    rng, nxt = np.random.default_rng(seed), every.copy()
    for t in range(n_epochs):
        alpha = 1 - t / n_epochs
        e = np.nonzero(nxt <= t)[0]
        nxt[e] += every[e]
        j, k = head[e], tail[e]
        d = Y[j] - Y[k]
        d2 = np.maximum((d ** 2).sum(1, keepdims=True), 1e-12)
        g = np.clip(-2 * a * b * d2 ** (b - 1) / (a * d2 ** b + 1) * d, -4, 4)
        np.add.at(Y, j, alpha * g)
        np.add.at(Y, k, -alpha * g)
        j = np.repeat(j, 5)
        d = Y[j] - Y[rng.integers(n, size=len(j))]
        d2 = (d ** 2).sum(1, keepdims=True)
        g = np.clip(2 * b / ((0.001 + d2) * (a * d2 ** b + 1)) * d, -4, 4)
        np.add.at(Y, j, alpha * g)
    return Y


def umap_learn(**kwargs):
    """umap-learn's UMAP with the classic layout (the option only exists from version 0.6 on)."""
    import inspect
    import umap  # pip install umap-learn

    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        kwargs["compatibility_layout"] = True
    return umap.UMAP(**kwargs)`;

export interface HandParams {
	nNeighbors: number;
	minDist: number;
	/** Your map, 24 rows of (x, y), rounded to 2 decimals. */
	map: number[][];
	/** Where the algorithm starts: your map or a random start. */
	start: 'yours' | 'random';
}

const rows = (m: number[][]) => m.map(([x, y]) => `    [${x}, ${y}],`).join('\n');

export const python = ({ nNeighbors, minDist, map, start }: HandParams) => `import io
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize_scalar
from sklearn.neighbors import NearestNeighbors

${loadDigitsPython}

${umapNumpy}


def cross_entropy(W, Y, a, b):
    """Fuzzy-set cross-entropy between the graph W and the map Y, over all pairs."""
    D2 = ((Y[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    q = np.clip(1 / (1 + a * D2 ** b), 1e-4, 1 - 1e-4)
    i, j = np.triu_indices(len(Y), 1)
    w, q = W[i, j], q[i, j]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.where(w > 0, w * np.log(w / q), 0) + np.where(w < 1, (1 - w) * np.log((1 - w) / (1 - q)), 0)).sum()


def best_size(Y):
    """Stretch the map to the size with the lowest cross-entropy: the score of its layout."""
    r = minimize_scalar(lambda lc: cross_entropy(W, Y * np.exp(lc), a, b),
                        bounds=(np.log(1e-3), np.log(1e3)), method="bounded")
    return np.exp(r.x), r.fun


X_all, target = load_digits14()
# the app's 24 digits: the first ${PER_CLASS} of each of ${HAND_CLASSES.join(', ')}
idx = np.concatenate([np.where(target == d)[0][:${PER_CLASS}] for d in (${HAND_CLASSES.join(', ')})])
X, labels = X_all[idx].astype(float), target[idx]

N_NEIGHBORS, MIN_DIST = ${nNeighbors}, ${minDist}
your_map = np.array([
${rows(map)}
])

W = fuzzy_graph(X, N_NEIGHBORS)
a, b = find_ab(MIN_DIST)
print(f"graph: {np.count_nonzero(np.triu(W))} edges; map similarity a = {a:.3f}, b = {b:.3f}")
size, ce = best_size(your_map)
print(f"your map:  cross-entropy {ce:.2f} (best at {size:.2f} times its size)")

# UMAP ${start === 'yours' ? 'from your map' : 'from a random start (not the same random numbers as the app)'}
start = ${start === 'yours' ? 'stretch(your_map)' : 'stretch(np.random.default_rng(0).uniform(-10, 10, (len(X), 2)))'}
try:
    Y = umap_learn(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, init=start, n_epochs=500,
                   random_state=0).fit_transform(X)
except ImportError:  # umap-learn is not installed (or in the browser): the same algorithm in NumPy
    Y = umap_layout(W, start, a, b)
size, ce = best_size(Y)
print(f"UMAP map:  cross-entropy {ce:.2f} (best at {size:.2f} times its size)")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, M, title in [(axes[0], your_map, "your map"), (axes[1], Y, "UMAP")]:
    for i, j in zip(*np.nonzero(np.triu(W))):
        ax.plot(M[[i, j], 0], M[[i, j], 1], color="tab:blue", alpha=0.6, lw=0.5 + 2.5 * W[i, j])
    for d, color in zip((${HAND_CLASSES.join(', ')}), ["tab:blue", "tab:olive", "tab:purple"]):
        m = labels == d
        ax.scatter(M[m, 0], M[m, 1], s=180, color=color, alpha=0.35, zorder=2)
        for x, y in M[m]:
            ax.text(x, y, str(d), ha="center", va="center", zorder=3)
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
plt.show()
`;

export interface CompareParams {
	nNeighbors: number;
	minDist: number;
}

export const pythonCompare = ({ nNeighbors, minDist }: CompareParams) => `import io
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

${loadDigitsPython}

${umapNumpy}


X, target = load_digits14()  # 600 images, 196 pixels each
X = X.astype(float)
N_NEIGHBORS, MIN_DIST = ${nNeighbors}, ${minDist}

start = time.perf_counter()
try:
    Z_umap = umap_learn(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, init="pca", random_state=0).fit_transform(X)
except ImportError:  # umap-learn is not installed (or in the browser): the same algorithm in NumPy
    Z_umap = umap_layout(fuzzy_graph(X, N_NEIGHBORS), stretch(PCA(2).fit_transform(X)), *find_ab(MIN_DIST))
t_umap = time.perf_counter() - start
start = time.perf_counter()
Z_tsne = TSNE(perplexity=30, random_state=0).fit_transform(X)
t_tsne = time.perf_counter() - start


def nearest_agrees(Z):
    """Share of points whose nearest other point shows the same digit."""
    _, ind = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)
    return np.mean(target[ind[:, 1]] == target)


print(f"196 pixels: {nearest_agrees(X):.1%}")
print(f"t-SNE map: {nearest_agrees(Z_tsne):.1%} in {t_tsne:.1f} s")
print(f"UMAP map:  {nearest_agrees(Z_umap):.1%} in {t_umap:.1f} s")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, name, Z in zip(axes, ["t-SNE", f"UMAP (n_neighbors={N_NEIGHBORS}, min_dist={MIN_DIST})"], [Z_tsne, Z_umap]):
    ax.scatter(Z[:, 0], Z[:, 1], c=target, cmap="tab10", s=60, alpha=0.4)
    for d in range(10):
        for x, y in Z[target == d]:
            ax.text(x, y, str(d), ha="center", va="center", fontsize=6)
    ax.set_title(name)
plt.show()
`;
