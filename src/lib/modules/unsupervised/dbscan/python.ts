export interface Params {
	/** GPS fixes in km. */
	x: number[];
	y: number[];
	/** True group per fix: 0 and 1 = the two paths, 2 = stray fix. */
	groups: number[];
	eps: number;
	minSamples: number;
}

export const python = ({ x, y, groups, eps, minSamples }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

# The GPS fixes shown above (km east, km north) and where they really come from
x = [${x.join(', ')}]
y = [${y.join(', ')}]
true_groups = [${groups.join(', ')}]  # 0, 1 = the two paths, 2 = stray fix
X = np.column_stack([x, y])

# Your settings
eps = ${eps}
min_samples = ${minSamples}

db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
labels = db.labels_  # -1 = noise
n_clusters = len(set(labels) - {-1})
print(f"clusters: {n_clusters}, noise points: {(labels == -1).sum()}")
print(f"core points: {len(db.core_sample_indices_)}")

# K-Means has to cut the plane into k = 2 compact pieces
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
print(f"adjusted Rand index  DBSCAN: {adjusted_rand_score(true_groups, labels):.2f}"
      f"   K-Means: {adjusted_rand_score(true_groups, km.labels_):.2f}")

# k-distance plot: distance to the min_samples-th nearest fix (the fix itself counts as the first)
dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
k_dist = np.sort(dist[:, -1])

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
noise = labels == -1
left.scatter(X[~noise, 0], X[~noise, 1], c=labels[~noise], cmap="tab10", s=18)
left.scatter(X[noise, 0], X[noise, 1], c="gray", marker="x", s=25)
left.set_aspect("equal")
left.set_title("DBSCAN (noise = gray crosses)")
right.plot(k_dist)
right.axhline(eps, linestyle="--", color="gray", label="eps")
right.set_xlabel("points, sorted")
right.set_ylabel(f"distance to the {min_samples}th nearest fix (km)")
right.legend()
plt.tight_layout()
plt.show()
`;
