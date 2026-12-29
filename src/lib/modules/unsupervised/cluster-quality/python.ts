export interface Params {
	/** The points as shown (km east, km north), after any dragging. */
	points: { x: number; y: number }[];
	/** Your grouping: the group of each point, 0-based. */
	groups: number[];
	/** Number of clusters K-Means gets. */
	k: number;
	/** 'm' multiplies every coordinate by 1000. */
	unit: 'km' | 'm';
}

const pair = (x: number, y: number) => `[${x}, ${y}]`;

export const python = ({ points, groups, k, unit }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_samples, silhouette_score)

# The points shown above (km east, km north) and your grouping
X = np.array([${points.map((p) => pair(p.x, p.y)).join(', ')}])${
	unit === 'm'
		? `
X = X * 1000  # in metres: same picture, other unit`
		: ''
}
yours = np.array(${JSON.stringify(groups)})


def inertia(X, labels):
    """Sum of squared distances of every point to the mean of its group."""
    return sum(((X[labels == c] - X[labels == c].mean(axis=0)) ** 2).sum() for c in np.unique(labels))


def scores(name, labels):
    print(f"{name:<16} inertia {inertia(X, labels):12.2f}   silhouette {silhouette_score(X, labels):5.2f}"
          f"   Calinski-Harabasz {calinski_harabasz_score(X, labels):7.1f}"
          f"   Davies-Bouldin {davies_bouldin_score(X, labels):5.2f}")


km = KMeans(n_clusters=${k}, n_init=50, random_state=0).fit(X)
scores("your grouping", yours)
scores(f"K-Means, k={km.n_clusters}", km.labels_)  # inertia here equals km.inertia_

# The same four scores for the best K-Means fit at each k
print()
for k in range(2, 7):
    labels = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X).labels_
    scores(f"K-Means, k={k}", labels)

# Silhouette diagram of your grouping: one bar per point, sorted within each group
s = silhouette_samples(X, yours)
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
left.scatter(X[:, 0], X[:, 1], color=plt.cm.tab10(yours))
left.set_xlabel("${unit} east")
left.set_ylabel("${unit} north")
y = 0
for c in np.unique(yours):
    vals = np.sort(s[yours == c])
    right.barh(np.arange(y, y + len(vals)), vals, height=1.0, color=plt.cm.tab10(c))
    y += len(vals) + 2
right.axvline(s.mean(), color="black", linestyle="--", label=f"mean {s.mean():.2f}")
right.set_xlabel("silhouette")
right.set_yticks([])
right.legend()
plt.tight_layout()
plt.show()
`;
