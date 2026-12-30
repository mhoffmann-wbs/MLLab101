import { DATA_BASE_URL, loadDigitsPython } from '#lib/python/digits.ts';
import { SHAPE_CSV, type ShapeId } from '#lib/data/clusters.ts';
import { HAND_CLASSES, HAND_INDICES, type Example } from './setup.ts';

export interface HandParams {
	example: Example;
	/** Colours example: the 24 RGB rows shown, and the grouping that made them. */
	colours: number[][];
	/** null: your own colours from the wheel. */
	grouping: number | null;
	perplexity: number;
	/** sklearn's `max_iter` (default 1000). */
	maxIter: number;
	/** Your map, 24 rows of (x, y), rounded to 2 decimals. */
	map: number[][];
	/** Where the algorithm starts: your map or sklearn's random start. */
	start: 'yours' | 'random';
}

const rows = (m: number[][]) => m.map(([x, y]) => `    [${x}, ${y}],`).join('\n');

export const python = (params: HandParams) =>
	params.example === 'colours' ? pythonColours(params) : pythonDigits(params);

const startComment = (start: HandParams['start']) =>
	start === 'yours'
		? 'starting from your map'
		: 'from a random start (not the same random numbers as the app)';
const startInit = (start: HandParams['start']) => (start === 'yours' ? 'your_map' : '"random"');

const pythonColours = ({
	colours,
	grouping,
	maxIter,
	perplexity,
	map,
	start
}: HandParams) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
# private helpers of scikit-learn, used here to score any map (yours) with t-SNE's own loss
from sklearn.manifold._t_sne import _joint_probabilities, _kl_divergence

# ${grouping === null ? 'your own 24 colours from the colour wheel' : `the app's 24 colours at grouping ${Math.round(grouping * 10) / 10}${grouping === 1 ? ' (four groups and a purple)' : grouping === 0 ? ' (evenly around the colour circle)' : ''}`}:
# red, green, blue (0-255), one row per swatch
X = np.array([
${colours.map((c) => `    [${c.join(', ')}],`).join('\n')}
], dtype=float)

perplexity = ${perplexity}
your_map = np.array([
${rows(map)}
])

# P: neighbourhoods in RGB; KL(P || Q) scores a map
P = _joint_probabilities(pairwise_distances(X, squared=True), perplexity, 0)
kl_yours = _kl_divergence(your_map.ravel(), P, 1, len(X), 2)[0]
print(f"your map:  KL = {kl_yours:.3f}")

# exact t-SNE (like the app), ${startComment(start)}
tsne = TSNE(perplexity=perplexity, method="exact", init=${startInit(start)}, learning_rate="auto",
            max_iter=${maxIter}, random_state=0)
Y = tsne.fit_transform(X)
print(f"t-SNE map: KL = {tsne.kl_divergence_:.3f} after {tsne.n_iter_ + 1} iterations")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, M, title in [(axes[0], your_map, "your map"), (axes[1], Y, "t-SNE")]:
    ax.scatter(M[:, 0], M[:, 1], c=X / 255, s=260, marker="s", edgecolors="grey")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
plt.show()
`;

const pythonDigits = ({ perplexity, maxIter, map, start }: HandParams) => `import io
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

# exact t-SNE (like the app), ${startComment(start)}
tsne = TSNE(perplexity=perplexity, method="exact", init=${startInit(start)}, learning_rate="auto",
            max_iter=${maxIter}, random_state=0)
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
    # The app runs up to 100000 iterations; 5000 keeps this run short. At a low perplexity the
    # map keeps growing for as long as it runs.
    "t-SNE": TSNE(perplexity=${perplexity}, max_iter=5000, random_state=0).fit_transform(X),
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

export type HidesShape = ShapeId | 'roll' | 'knot';

interface HidesParams {
	shape: HidesShape;
	perplexity: number;
	data: { X: number[][]; group: number[] };
	/** Swiss roll and knot: the position along the curve of every point. */
	t?: number[];
}

const SPREAD = `spread = [np.linalg.norm(P[group == g] - P[group == g].mean(0), axis=1).mean() for g in (0, 1)]`;
const GAP = `def measure(P):
    """Gap between the centres of groups 1 and 2, divided by the gap between groups 0 and 1."""
    c = [P[group == g].mean(0) for g in (0, 1, 2)]
    return np.linalg.norm(c[1] - c[2]) / np.linalg.norm(c[0] - c[1])`;
const SILHOUETTE = `def measure(P):
    """Best silhouette of K-Means over k = 2…8: higher means clumpier."""
    return max(silhouette_score(P, KMeans(k, n_init=10, random_state=0).fit_predict(P))
               for k in range(2, 9))`;
const HIDES_MEASURE: Record<ShapeId, string> = {
	sizes: `def measure(P):
    """Spread of the wide group divided by the spread of the tight group."""
    ${SPREAD}
    return spread[1] / spread[0]`,
	distances: GAP,
	distances200: GAP,
	noise: SILHOUETTE,
	noise100: SILHOUETTE,
	nested: `def measure(P):
    """Spread of the outer group divided by the spread of the inner group (in all dimensions)."""
    ${SPREAD}
    return spread[0] / spread[1]`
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
                       random_state=0, max_iter=5000).fit_transform(X),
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
		: shape === 'knot'
			? pythonKnot(data.X, perplexity)
			: pythonOthers(shape, perplexity, data);

const loadShape = (file: string) => `def load_shape(name):
    """The app's points: one row per point, its group first, then its coordinates."""
    url = "${DATA_BASE_URL}" + name
    try:
        from pyodide.http import open_url  # in the browser (Pyodide)
        text = open_url(url).read()
    except ImportError:  # in a normal Python install
        from urllib.request import urlopen
        text = urlopen(url).read().decode()
    table = np.loadtxt(io.StringIO(text), delimiter=",")
    return table[:, 1:], table[:, 0].astype(int)

X, group = load_shape("${file}")`;

const pythonOthers = (shape: ShapeId, perplexity: number, data: HidesParams['data']) => {
	const file = (SHAPE_CSV as Record<string, string>)[shape];
	const dims = data.X[0]?.length ?? 2;
	const silhouette = shape === 'noise' || shape === 'noise100';
	const input =
		shape === 'noise100'
			? `print("input, first two coordinates:", round(measure(X[:, :2]), 2))`
			: `print("input${dims > 2 ? ` (all ${dims} dimensions)` : ''}:", round(measure(X), 2))`;
	const loop =
		shape === 'distances200'
			? `# 600 points: an exact run takes a while (longer in the browser). Try 5, 30 and 100.
for perplexity in (${perplexity},):`
			: `for perplexity in (2, 5, 30, 50, 100):`;
	return `${file ? 'import io\n' : ''}import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE${
		silhouette
			? `
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score`
			: ''
	}

${
	file
		? `# The ${data.X.length} input points shown above (${dims} coordinates each) and the group of each
${loadShape(file)}`
		: `# The ${data.X.length} input points shown above and the group of each
X = np.array(${JSON.stringify(data.X)})
group = np.array(${JSON.stringify(data.group)})`
}

${HIDES_MEASURE[shape]}

${input}
maps = {}
${loop}
    # Like the app: exact gradients, start from PCA. The app runs up to 100000 iterations; 5000
    # keep this short, and at a low perplexity the map keeps changing for that long. Every run is
    # chaotic, so the numbers come out close to the app's, not identical.
    maps[perplexity] = TSNE(perplexity=perplexity, method="exact", init="pca",
                            random_state=0, max_iter=5000).fit_transform(X)
    print(f"t-SNE map, perplexity {perplexity:3d}:", round(measure(maps[perplexity]), 2))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
axes[0].scatter(X[:, 0], X[:, 1], c=group, cmap="tab10", vmax=9, s=15)
axes[0].set_aspect("equal")
axes[0].set_title("${dims > 2 ? 'input, first two coordinates' : 'input'}")
M = maps[${perplexity}]
axes[1].scatter(M[:, 0], M[:, 1], c=group, cmap="tab10", vmax=9, s=15)
axes[1].set_aspect("equal")
axes[1].set_title("t-SNE, perplexity ${perplexity}")
plt.show()
`;
};

const pythonKnot = (X: number[][], perplexity: number) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# The trefoil knot shown above: 200 points in 3-D, in order along the knot (the last one is
# next to the first)
X = np.array(${JSON.stringify(X)})

def breaks(Y, factor=6):
    """Steps from one point to the next that the map stretches more than 6 times the median."""
    stretch = (np.linalg.norm(Y - np.roll(Y, -1, axis=0), axis=1)
               / np.linalg.norm(X - np.roll(X, -1, axis=0), axis=1))
    return int((stretch > factor * np.median(stretch)).sum())

# Five runs from random starts. The app's random starts are not the same numbers as
# scikit-learn's, so the maps differ, but not how much they differ from each other.
maps = [TSNE(perplexity=${perplexity}, method="exact", init="random", random_state=seed,
             max_iter=5000).fit_transform(X)
        for seed in range(5)]
print("breaks in the loop, perplexity ${perplexity}:", [breaks(M) for M in maps])

fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
t = np.arange(len(X))
for seed, (ax, M) in enumerate(zip(axes, maps)):
    ax.plot(*np.vstack([M, M[:1]]).T, color="lightgrey", lw=0.6)
    ax.scatter(M[:, 0], M[:, 1], c=t, cmap="twilight", s=8)
    ax.set_aspect("equal")
    ax.set_title(f"random_state={seed}")
plt.show()
`;
