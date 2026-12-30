export interface Params {
	names: string[];
	points: [number, number][];
	method: 'single' | 'complete' | 'average' | 'ward';
	/** Number of clusters at the current cut. */
	k: number;
	/** Height of the current cut. */
	cut: number;
}

export const python = ({ names, points, method, k, cut }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

# The villages shown above: position on the map (km)
names = [${names.map((n) => `"${n}"`).join(', ')}]
X = np.array([
${points.map(([x, y]) => `    [${x}, ${y}]`).join(',\n')},
])

# The history of merges: each row joins two clusters (ids 0-${names.length - 1} are villages,
# new clusters get the next ids), the distance of the merge and the size of the new cluster
Z = linkage(X, method="${method}")
print(np.round(Z, 2))

# Cut the tree into k clusters (the dashed line above is at about ${Number(cut.toFixed(2))})
k = ${k}
labels = fcluster(Z, t=k, criterion="maxclust")
for c in sorted(set(labels)):
    print(f"cluster {c}:", [n for n, l in zip(names, labels) if l == c])

# scikit-learn builds the same tree when you ask for k clusters
sk = AgglomerativeClustering(n_clusters=k, linkage="${method}").fit_predict(X)
print("same clusters as scipy:", adjusted_rand_score(labels, sk) == 1.0)

# Dendrogram, with the links below the cut coloured by cluster
plt.figure(figsize=(8, 4))
dendrogram(Z, labels=names, color_threshold=${Number(cut.toFixed(2))})
plt.axhline(${Number(cut.toFixed(2))}, color="gray", linestyle="--")
plt.ylabel("merge distance")
plt.show()
`;

export interface SettlementParams {
	points: number[][];
	/** True settlement per house: 0 = river village, 1 = town, 2 = hamlet. */
	groups: number[];
	/** Number of clusters each tree is cut into. */
	k: number;
	/** Your linkage and cut height (You mode). */
	yours?: { method: Params['method']; cut: number };
}

export const pythonSettlements = ({
	points,
	groups,
	k,
	yours
}: SettlementParams) => `import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import adjusted_rand_score

# The 40 houses shown above: position on the map (km)
X = np.array([
${points.map(([x, y]) => `    [${x}, ${y}]`).join(',\n')},
])
# The settlement each house belongs to: 0 = river village, 1 = town, 2 = hamlet
settlement = np.array([${groups.join(', ')}])
${
	yours
		? `
# Your choice: ${yours.method} linkage, cut at ${Number(yours.cut.toFixed(2))}
# (fcluster keeps every merge at or below the cut height)
mine = fcluster(linkage(X, method="${yours.method}"), t=${Number(yours.cut.toFixed(2))}, criterion="distance")
print("your clusters:", len(set(mine)), "agreement (ARI):", round(adjusted_rand_score(settlement, mine), 2))
`
		: ''
}
# All four linkages, each tree cut into k clusters
k = ${k}
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
for j, method in enumerate(["single", "complete", "average", "ward"]):
    Z = linkage(X, method=method)
    labels = fcluster(Z, t=k, criterion="maxclust")
    ari = adjusted_rand_score(settlement, labels)
    print(f"{method:9s} ARI = {ari:.2f}  cluster sizes: {np.bincount(labels)[1:]}")
    axes[0, j].scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10")
    axes[0, j].set_title(f"{method}, ARI {ari:.2f}")
    axes[0, j].set_aspect("equal")
    # The cut lies halfway between the merge that leaves k clusters and the next one
    cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2
    dendrogram(Z, ax=axes[1, j], no_labels=True, color_threshold=cut)
    axes[1, j].axhline(cut, color="gray", linestyle="--")
plt.tight_layout()
plt.show()
`;

export interface TopDownParams {
	points: number[][];
	/** The grouping a person sees, per house. */
	groups: number[];
	/** Comment on the grouping's labels. */
	truthComment: string;
	/** Linkage to compare with. */
	method: Params['method'];
	/** Number of groups to compare (at least 2). */
	k: number;
	/** Your groups (You mode): one label per house. */
	mine?: number[];
}

export const pythonTopDown = ({
	points,
	groups,
	truthComment,
	method,
	k,
	mine
}: TopDownParams) => `import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import BisectingKMeans, KMeans
from sklearn.metrics import adjusted_rand_score

# The 40 houses shown above: position on the map (km)
X = np.array([
${points.map(([x, y]) => `    [${x}, ${y}]`).join(',\n')},
])
# ${truthComment}
truth = np.array([${groups.join(', ')}])


def spread(X, labels):
    """Sum of squared distances of every house to the centre of its group (km²)."""
    return sum(((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum() for c in np.unique(labels))

${
	mine
		? `
# Your groups, split by hand
mine = np.array([${mine.join(', ')}])
print(f"you:               {len(set(mine))} groups, spread {spread(X, mine):7.2f}, ARI {adjusted_rand_score(truth, mine):.2f}")
`
		: ''
}
# Top down: again and again, split the group with the largest spread by 2-means.
# 50 restarts per split, so that every split is the best one.
k = ${Math.max(2, k)}
top_down = BisectingKMeans(n_clusters=k, n_init=50, random_state=0,
                           bisecting_strategy="biggest_inertia").fit(X)
print(f"bisecting k-means: {k} groups, spread {top_down.inertia_:7.2f}, "
      f"ARI {adjusted_rand_score(truth, top_down.labels_):.2f}")

# Bottom up: ${method} linkage, its tree cut into the same number of groups
bottom_up = fcluster(linkage(X, method="${method}"), t=k, criterion="maxclust")
print(f"${method} linkage:${' '.repeat(Math.max(1, 10 - method.length))}{k} groups, spread {spread(X, bottom_up):7.2f}, "
      f"ARI {adjusted_rand_score(truth, bottom_up):.2f}")

# Plain k-means places all k centres at once and can still move every house
flat = KMeans(n_clusters=k, n_init=20, random_state=0).fit(X)
print(f"k-means:           {k} groups, spread {flat.inertia_:7.2f}, "
      f"ARI {adjusted_rand_score(truth, flat.labels_):.2f}")

panels = [("bisecting k-means", top_down.labels_), ("${method} linkage", bottom_up), ("k-means", flat.labels_)]${
	mine
		? `
panels.insert(0, ("you", mine))`
		: ''
}
fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 4))
for ax, (title, labels) in zip(axes, panels):
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10")
    ax.set_title(f"{title}: spread {spread(X, labels):.2f}")
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()
`;
