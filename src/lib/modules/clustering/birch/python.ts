import { strikeCellOf, STRIKES_CSV } from '#lib/data/clusters.ts';
import { DATA_BASE_URL } from '#lib/python/digits.ts';

export interface Params {
	/** The first strikes, in the order they arrived: km east, km north. */
	strikes: number[][];
	threshold: number;
	branching: number;
	/** Groups in the global step. */
	k: number;
	/** How many summaries you needed, once you have sorted all strikes by hand. */
	yours?: number;
}

const num = (v: number) => Number(v.toFixed(2));

export const python = ({ strikes, threshold, branching, k, yours }: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import Birch
from sklearn.metrics import adjusted_rand_score

# The first ${strikes.length} lightning strikes shown above, in the order they arrived: km east, km north
X = np.array([${strikes.map(([x, y]) => `[${x}, ${y}]`).join(', ')}])
# The storm cell each strike came from (only used to check the result)
cell = np.array(${JSON.stringify(strikeCellOf.slice(0, strikes.length))})

# One pass: every strike walks down the CF tree to the closest summary and joins it if the
# radius stays within the threshold; a node with more than branching_factor entries splits.
model = Birch(threshold=${num(threshold)}, branching_factor=${branching}, n_clusters=${k}).fit(X)
print(len(X), "strikes ->", len(model.subcluster_centers_), "summaries")${
	yours !== undefined
		? `
print("you needed", ${yours})`
		: ''
}

# What a summary keeps: N, the linear sum LS and the sum of squares SS. Centre and radius follow.
leaf = model.dummy_leaf_.next_leaf_
while leaf is not None:
    for sc in leaf.subclusters_:
        n, ls, ss = sc.n_samples_, sc.linear_sum_, sc.squared_sum_
        centre = ls / n
        radius = np.sqrt(max(0.0, ss / n - centre @ centre))
        print(f"N = {n:2d}  centre ({centre[0]:5.2f}, {centre[1]:5.2f})  radius {radius:.2f} km")
    leaf = leaf.next_leaf_

# Global step: Ward linkage on the summary centres; every strike takes the group of its nearest centre
print("group of each summary:", model.subcluster_labels_)
print("adjusted Rand index against the storm cells:", round(adjusted_rand_score(cell, model.labels_), 2))

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(X[:, 0], X[:, 1], c=model.labels_, cmap="tab10", s=20)
for c in model.subcluster_centers_:
    ax.plot(*c, "k+")
ax.set_xlabel("km east")
ax.set_ylabel("km north")
ax.set_aspect("equal")
plt.show()
`;

export type StreamOrder = 'recorded' | 'reversed' | 'westEast';

const ORDER: Record<StreamOrder, string> = {
	recorded: `order = np.arange(len(X))  # as recorded`,
	reversed: `order = np.arange(len(X))[::-1]  # reversed`,
	westEast: `order = np.argsort(X[:, 0], kind="stable")  # west to east`
};

export const pythonStream = ({
	threshold,
	order,
	k
}: {
	threshold: number;
	order: StreamOrder;
	k: number;
}) => `import io
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import Birch
from sklearn.metrics import adjusted_rand_score


def load_strikes():
    """The app's 2,000 strikes: storm cell, km east, km north (one row per strike)."""
    url = "${DATA_BASE_URL}${STRIKES_CSV}"
    try:
        from pyodide.http import open_url  # in the browser (Pyodide)
        text = open_url(url).read()
    except ImportError:  # in a normal Python install
        from urllib.request import urlopen
        text = urlopen(url).read().decode()
    table = np.loadtxt(io.StringIO(text), delimiter=",")
    return table[:, 1:], table[:, 0].astype(int)


X, cell = load_strikes()
${ORDER[order]}
X, cell = X[order], cell[order]

# Read the stream in chunks of 50 with partial_fit; the tree only ever holds summaries.
# n_clusters=None skips the global step until the end.
model = Birch(threshold=${num(threshold)}, n_clusters=None)
read, counts = [], []
for start in range(0, len(X), 50):
    model.partial_fit(X[start:start + 50])
    read.append(start + 50)
    counts.append(len(model.subcluster_centers_))
print(len(X), "strikes ->", counts[-1], "summaries, or", 4 * counts[-1], "numbers instead of", X.size)

# Global step: Ward linkage on the summary centres, then every strike joins its nearest centre
model.set_params(n_clusters=${k})
model.partial_fit()
labels = model.predict(X)
print("adjusted Rand index against the storm cells:", round(adjusted_rand_score(cell, labels), 2))

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
left.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=3)
left.scatter(*model.subcluster_centers_.T, c="black", marker="+")
left.set_xlabel("km east")
left.set_ylabel("km north")
left.set_aspect("equal")
right.plot(read, counts)
right.set_xlabel("strikes read")
right.set_ylabel("summaries")
plt.tight_layout()
plt.show()
`;
