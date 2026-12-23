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
