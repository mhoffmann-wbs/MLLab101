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
