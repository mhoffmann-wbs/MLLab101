import { loadDigitsPython } from '#lib/python/digits.ts';
import { HAND_CLASSES, HAND_INDICES } from './setup.ts';

export interface HandParams {
	perplexity: number;
	/** Your map, 24 rows of (x, y), rounded to 2 decimals. */
	map: number[][];
	/** Where the algorithm starts: your map or sklearn's random start. */
	start: 'yours' | 'random';
}

const rows = (m: number[][]) => m.map(([x, y]) => `    [${x}, ${y}],`).join('\n');

export const python = ({ perplexity, map, start }: HandParams) => `import io
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
# private helpers of scikit-learn, used here to score any map (yours) with t-SNE's own loss
from sklearn.manifold._t_sne import _joint_probabilities, _kl_divergence

${loadDigitsPython}

X_all, target = load_digits14()
# the app's 24 digits (eight each of ${HAND_CLASSES.join(', ')}), as rows of the table
idx = [${HAND_INDICES.join(', ')}]
X, labels = X_all[idx].astype(float), target[idx]

perplexity = ${perplexity}
your_map = np.array([
${rows(map)}
])

# P: neighbourhoods among the 196 pixels; KL(P || Q) scores a map
P = _joint_probabilities(pairwise_distances(X, squared=True), perplexity, 0)
kl_yours = _kl_divergence(your_map.ravel(), P, 1, len(X), 2)[0]
print(f"your map:  KL = {kl_yours:.3f}")

# exact t-SNE (like the app), ${start === 'yours' ? 'starting from your map' : 'from a random start (not the same random numbers as the app)'}
tsne = TSNE(perplexity=perplexity, method="exact", init=${start === 'yours' ? 'your_map' : '"random"'}, learning_rate="auto", random_state=0)
Y = tsne.fit_transform(X)
print(f"t-SNE map: KL = {tsne.kl_divergence_:.3f} after {tsne.n_iter_ + 1} iterations")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, M, title in [(axes[0], your_map, "your map"), (axes[1], Y, "t-SNE")]:
    for d, color in zip((${HAND_CLASSES.join(', ')}), ["tab:blue", "tab:olive", "tab:purple"]):
        m = labels == d
        ax.scatter(M[m, 0], M[m, 1], s=180, color=color, alpha=0.35)
        for x, y in M[m]:
            ax.text(x, y, str(d), ha="center", va="center")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
plt.show()
`;

export interface AllParams {
	perplexity: number;
}

export const pythonAll = ({ perplexity }: AllParams) => `import io
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

${loadDigitsPython}

X, target = load_digits14()  # 600 images, 196 pixels each
X = X.astype(float)

maps = {
    "PCA": PCA(n_components=2).fit_transform(X),
    # the app uses method="exact"; the default (Barnes-Hut) is an approximation that scales to
    # many thousands of points. Both start from PCA, and every run lands on a different map.
    "t-SNE": TSNE(perplexity=${perplexity}, random_state=0).fit_transform(X),
}

def nearest_agrees(Z):
    """Share of points whose nearest other point shows the same digit."""
    _, ind = NearestNeighbors(n_neighbors=2).fit(Z).kneighbors(Z)
    return np.mean(target[ind[:, 1]] == target)

print(f"196 pixels: {nearest_agrees(X):.1%}")
for name, Z in maps.items():
    print(f"{name} map: {nearest_agrees(Z):.1%}")

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, (name, Z) in zip(axes, maps.items()):
    ax.scatter(Z[:, 0], Z[:, 1], c=target, cmap="tab10", s=60, alpha=0.4)
    for d in range(10):
        for x, y in Z[target == d]:
            ax.text(x, y, str(d), ha="center", va="center", fontsize=6)
    ax.set_title(name)
plt.show()
`;

interface HidesParams {
	shape: 'sizes' | 'distances' | 'noise' | 'roll';
	perplexity: number;
	data: { X: number[][]; group: number[] };
	/** Swiss roll: the position along the roll of every point. */
	t?: number[];
}

const HIDES_MEASURE: Record<'sizes' | 'distances' | 'noise', string> = {
	sizes: `def measure(P):
    """Spread of the wide group divided by the spread of the tight group."""
    spread = [np.linalg.norm(P[group == g] - P[group == g].mean(0), axis=1).mean() for g in (0, 1)]
    return spread[1] / spread[0]`,
	distances: `def measure(P):
    """Gap between the centres of groups 1 and 2, divided by the gap between groups 0 and 1."""
    c = [P[group == g].mean(0) for g in (0, 1, 2)]
    return np.linalg.norm(c[1] - c[2]) / np.linalg.norm(c[0] - c[1])`,
	noise: `def measure(P):
    """Best silhouette of K-Means over k = 2…8: higher means clumpier."""
    return max(silhouette_score(P, KMeans(k, n_init=10, random_state=0).fit_predict(P))
               for k in range(2, 9))`
};

const pythonRoll = (X: number[][], t: number[], perplexity: number) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

# The Swiss roll shown above: [x, height, z], and t, the position along the roll
X = np.array(${JSON.stringify(X)})
t = np.array(${JSON.stringify(t)})

# Where each point lies on the unrolled sheet: arc length along the spiral, and the height
arc = 0.5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t))
sheet = np.column_stack([arc, X[:, 1]])

def neighbours_kept(A, B, k=10):
    """Share of each point's k nearest neighbours in A that are also among its k nearest in B."""
    a = NearestNeighbors(n_neighbors=k + 1).fit(A).kneighbors(A)[1][:, 1:]
    b = NearestNeighbors(n_neighbors=k + 1).fit(B).kneighbors(B)[1][:, 1:]
    return np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(A))])

maps = {
    "PCA": PCA(n_components=2).fit_transform(X),
    # exact gradients, start from PCA; runs are chaotic, so the numbers are close to the app's.
    # Try perplexity 5 and 100 too.
    "t-SNE ${perplexity}": TSNE(perplexity=${perplexity}, method="exact", init="pca",
                       random_state=0).fit_transform(X),
}
for name, M in maps.items():
    print(f"{name:12s} keeps {neighbours_kept(sheet, M):.0%} of the sheet neighbours")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, name in zip(axes, ["PCA", "t-SNE ${perplexity}"]):
    ax.scatter(maps[name][:, 0], maps[name][:, 1], c=t, cmap="coolwarm", s=12)
    ax.set_aspect("equal")
    ax.set_title(name)
plt.show()
`;

export const pythonHides = ({ shape, perplexity, data, t }: HidesParams) =>
	shape === 'roll'
		? pythonRoll(data.X, t ?? [], perplexity)
		: pythonOthers(shape, perplexity, data);

const pythonOthers = (
	shape: 'sizes' | 'distances' | 'noise',
	perplexity: number,
	data: HidesParams['data']
) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE${
	shape === 'noise'
		? `
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score`
		: ''
}

# The ${data.X.length} input points shown above and the group of each
X = np.array(${JSON.stringify(data.X)})
group = np.array(${JSON.stringify(data.group)})

${HIDES_MEASURE[shape]}

print("input:", round(measure(X), 2))
maps = {}
for perplexity in (5, 30, 100):
    # Like the app: exact gradients, start from PCA. Every run is chaotic, so the numbers come out
    # close to the app's, not identical.
    maps[perplexity] = TSNE(perplexity=perplexity, method="exact", init="pca",
                            random_state=0).fit_transform(X)
    print(f"t-SNE map, perplexity {perplexity:3d}:", round(measure(maps[perplexity]), 2))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
axes[0].scatter(X[:, 0], X[:, 1], c=group, cmap="tab10", vmax=9, s=15)
axes[0].set_aspect("equal")
axes[0].set_title("input")
M = maps[${perplexity}]
axes[1].scatter(M[:, 0], M[:, 1], c=group, cmap="tab10", vmax=9, s=15)
axes[1].set_aspect("equal")
axes[1].set_title("t-SNE, perplexity ${perplexity}")
plt.show()
`;

interface UmapParams {
	nNeighbors: number;
	minDist: number;
}

export const pythonUmap = ({ nNeighbors, minDist }: UmapParams) => `import io
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

${loadDigitsPython}

X, target = load_digits14()  # 600 images, 196 pixels each
X = X.astype(float)
N_NEIGHBORS, MIN_DIST = ${nNeighbors}, ${minDist}


def umap_numpy(X, n_neighbors=15, min_dist=0.1, n_epochs=500, seed=0):
    """The classic UMAP algorithm in NumPy, as in the app (umap-learn is not available in the browser)."""
    n = len(X)
    # 1. Neighbour graph: rho = distance to the nearest neighbour, sigma so the weights sum to log2(k)
    dist, ind = NearestNeighbors(n_neighbors=n_neighbors).fit(X).kneighbors(X)  # itself first
    rho, target_sum, sigma = dist[:, 1], np.log2(n_neighbors), np.ones(n)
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
    W[np.repeat(np.arange(n), n_neighbors - 1), ind[:, 1:].ravel()] = np.exp(
        -np.maximum(dist[:, 1:] - rho[:, None], 0) / sigma[:, None]).ravel()
    W = W + W.T - W * W.T  # fuzzy union of both directions
    W[W < W.max() / n_epochs] = 0
    head, tail = np.nonzero(W)
    every = W.max() / W[head, tail]  # an edge is pulled once every 'every' epochs
    # 2. Similarity on the map: 1 / (1 + a d^2b), fitted to min_dist
    x = np.linspace(0, 3, 300)
    (a, b), _ = curve_fit(lambda x, a, b: 1 / (1 + a * x ** (2 * b)), x,
                          np.where(x < min_dist, 1.0, np.exp(-(x - min_dist))))
    # 3. Start from PCA, stretched to [0, 10], then SGD: pull along edges, push from 5 random points
    Y = PCA(2).fit_transform(X)
    Y = 10 * (Y - Y.min(0)) / (Y.max(0) - Y.min(0))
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


start = time.perf_counter()
try:
    import umap  # pip install umap-learn

    Z_umap = umap.UMAP(n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, init="pca", random_state=0).fit_transform(X)
except ImportError:
    Z_umap = umap_numpy(X, N_NEIGHBORS, MIN_DIST)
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
