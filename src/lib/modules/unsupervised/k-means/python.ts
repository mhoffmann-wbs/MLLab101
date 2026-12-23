export interface Params {
	/** Delivery stops: km east, km north. */
	stops: { x: number; y: number }[];
	k: number;
	/** Your depots (k of them). */
	depots: [number, number][];
}

const pair = (x: number, y: number) => `[${x}, ${y}]`;

export const python = ({ stops, k, depots }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# The delivery stops shown above: km east, km north
X = np.array([${stops.map((p) => pair(p.x, p.y)).join(', ')}])

# Your depots (k = ${k}) as the starting point; n_init=1 runs Lloyd's algorithm once from them
yours = np.array([${depots.map((p) => pair(p[0], p[1])).join(', ')}])
start = KMeans(n_clusters=${k}, init=yours, n_init=1).fit(X)
print("from your depots, inertia =", round(start.inertia_, 1), "after", start.n_iter_, "iterations")
print(np.round(start.cluster_centers_, 2))

# Ten k-means++ starts, the best result is kept
best = KMeans(n_clusters=${k}, init="k-means++", n_init=10, random_state=0).fit(X)
print("best of 10 starts, inertia =", round(best.inertia_, 1))
print(np.round(best.cluster_centers_, 2))

# Elbow: inertia of the best fit for each k
ks = range(1, 9)
inertias = [KMeans(n_clusters=i, n_init=20, random_state=0).fit(X).inertia_ for i in ks]

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.scatter(X[:, 0], X[:, 1], c=best.labels_, cmap="tab10")
left.scatter(*best.cluster_centers_.T, c="black", marker="s", s=80)
left.set_xlabel("km east")
left.set_ylabel("km north")
right.plot(ks, inertias, marker="o")
right.set_xlabel("k")
right.set_ylabel("inertia")
plt.tight_layout()
plt.show()
`;
