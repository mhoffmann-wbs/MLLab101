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
