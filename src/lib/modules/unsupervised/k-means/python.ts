import { placeOf, streetOf } from '#lib/data/clusters.ts';

/** The known grouping of the second and third example, for the adjusted Rand index. */
const TRUTH = {
	streets: {
		name: 'street',
		labels: streetOf,
		comment: '0 = southern street, 1 = northern street',
		follow: 'Does the grouping follow the streets?',
		gmm: `# A Gaussian mixture can stretch each group into a long ellipse. Started from K-Means
# (the default) it stays in the same west/east split; 10 starts from random stops find the streets.`
	},
	places: {
		name: 'place',
		labels: placeOf,
		comment: '0 = town, 1 = village',
		follow: 'Does the grouping follow town and village?',
		gmm: `# A Gaussian mixture gives each group its own spread and weight, so the boundary moves
# close to the tight village. Here both starts find the two places.`
	}
};

export interface Params {
	/** Delivery stops: km east, km north. */
	stops: { x: number; y: number }[];
	k: number;
	/** The starting depots (k of them): yours, or the random start in Algorithm mode. */
	depots: [number, number][];
	/** Second or third example: compare with the known streets or places. */
	truth?: keyof typeof TRUTH;
}

const pair = (x: number, y: number) => `[${x}, ${y}]`;

export const python = ({ stops, k, depots, truth }: Params) => {
	const tr = truth ? TRUTH[truth] : undefined;
	return `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans${
		tr
			? `
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture`
			: ''
	}

# The delivery stops shown above: km east, km north
X = np.array([${stops.map((p) => pair(p.x, p.y)).join(', ')}])${
		tr
			? `
${tr.name} = np.array(${JSON.stringify(tr.labels)})  # ${tr.comment}`
			: ''
	}

# The starting depots (k = ${k}); n_init=1 runs Lloyd's algorithm once from them
yours = np.array([${depots.map((p) => pair(p[0], p[1])).join(', ')}])
start = KMeans(n_clusters=${k}, init=yours, n_init=1).fit(X)
print("from the starting depots, inertia =", round(start.inertia_, 1), "after", start.n_iter_, "iterations")
print(np.round(start.cluster_centers_, 2))

# Ten k-means++ starts, the best result is kept
best = KMeans(n_clusters=${k}, init="k-means++", n_init=10, random_state=0).fit(X)
print("best of 10 starts, inertia =", round(best.inertia_, 1))
print(np.round(best.cluster_centers_, 2))
${
	tr
		? `
# ${tr.follow} 1 = exactly, 0 = no better than chance
print("adjusted Rand index, from the start:", round(adjusted_rand_score(${tr.name}, start.labels_), 2))
print("adjusted Rand index, best K-Means:", round(adjusted_rand_score(${tr.name}, best.labels_), 2))

${tr.gmm}
for init in ["kmeans", "random_from_data"]:
    gm = GaussianMixture(${k}, init_params=init, n_init=10, random_state=0).fit(X)
    print(f"{init:<17} mean log-likelihood {gm.score(X):.3f}",
          "adjusted Rand index", round(adjusted_rand_score(${tr.name}, gm.predict(X)), 2))
`
		: ''
}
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
};
