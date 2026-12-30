export interface Params {
	/** GPS fixes in km. */
	x: number[];
	y: number[];
	/** True group per fix: 0 and 1 = the two paths, 2 = stray fix. */
	groups: number[];
	eps: number;
	minSamples: number;
	/** Second example: groups of different density (0 playground, 1 café, 2 meadow, 3 stray). */
	densities?: boolean;
	/** What Algorithm mode shows; the plot follows it. */
	algo?: 'dbscan' | 'optics' | 'hdbscan';
	/** OPTICS: clusters from the steepness ξ or from a cut at eps. */
	extract?: 'xi' | 'cut';
	xi?: number;
}

export const python = ({
	x,
	y,
	groups,
	eps,
	minSamples,
	densities,
	algo = 'dbscan',
	extract = 'xi',
	xi = 0.05
}: Params) => `import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import ${['DBSCAN', 'HDBSCAN', ...(densities ? [] : ['KMeans']), ...(algo === 'optics' ? ['OPTICS', 'cluster_optics_dbscan'] : [])].join(', ')}
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

# The GPS fixes shown above (km east, km north) and where they really come from
x = [${x.join(', ')}]
y = [${y.join(', ')}]
true_groups = [${groups.join(', ')}]  # ${densities ? '0 = playground, 1 = café terrace, 2 = meadow, 3 = stray fix' : '0, 1 = the two paths, 2 = stray fix'}
X = np.column_stack([x, y])

# Your settings
eps = ${eps}
min_samples = ${minSamples}

db = DBSCAN(eps=eps, min_samples=min_samples).fit(X)
labels = db.labels_  # -1 = noise
n_clusters = len(set(labels) - {-1})
print(f"clusters: {n_clusters}, noise points: {(labels == -1).sum()}")
print(f"core points: {len(db.core_sample_indices_)}")

${
	densities
		? `print(f"adjusted Rand index, your eps: {adjusted_rand_score(true_groups, labels):.2f}")

# Every single eps at this min_samples: none finds all three groups
grid = np.round(np.arange(0.03, 0.505, 0.01), 2)
scores = [adjusted_rand_score(true_groups, DBSCAN(eps=e, min_samples=min_samples).fit(X).labels_) for e in grid]
best = int(np.argmax(scores))
print(f"best single eps: {grid[best]}  adjusted Rand index {scores[best]:.2f}")

`
		: `# K-Means has to cut the plane into k = 2 compact pieces
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
print(f"adjusted Rand index  DBSCAN: {adjusted_rand_score(true_groups, labels):.2f}"
      f"   K-Means: {adjusted_rand_score(true_groups, km.labels_):.2f}")
`
}
# HDBSCAN builds the clusters for every eps at once and keeps the most stable ones,
# so each group may have its own density (min_samples defaults to min_cluster_size)
hdb = HDBSCAN(min_cluster_size=min_samples, copy=True).fit(X)
print(f"HDBSCAN: {len(set(hdb.labels_) - {-1})} clusters, {(hdb.labels_ == -1).sum()} noise points,"
      f" adjusted Rand index {adjusted_rand_score(true_groups, hdb.labels_):.2f}")
${algo === 'hdbscan' ? 'labels = hdb.labels_  # plot the HDBSCAN result\n' : ''}${
	algo === 'optics'
		? `
# OPTICS visits the fixes so that each next one is the easiest to reach from those before;
# its reachability plot holds the DBSCAN result for every eps
xi = ${xi}
opt = OPTICS(min_samples=min_samples, xi=xi).fit(X)
reach = opt.reachability_[opt.ordering_]
cut = cluster_optics_dbscan(reachability=opt.reachability_, core_distances=opt.core_distances_,
                            ordering=opt.ordering_, eps=eps)
for name, lab in [(f"OPTICS, xi = {xi}", opt.labels_), (f"OPTICS, cut at eps = {eps}", cut)]:
    print(f"{name}: {len(set(lab) - {-1})} clusters, {(lab == -1).sum()} noise points,"
          f" adjusted Rand index {adjusted_rand_score(true_groups, lab):.2f}")
labels = ${extract === 'xi' ? 'opt.labels_' : 'cut'}  # plot this OPTICS result
`
		: `
# k-distance plot: distance to the min_samples-th nearest fix (the fix itself counts as the first)
dist, _ = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)
k_dist = np.sort(dist[:, -1])
`
}
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
noise = labels == -1
left.scatter(X[~noise, 0], X[~noise, 1], c=labels[~noise], cmap="tab10", s=18)
left.scatter(X[noise, 0], X[noise, 1], c="gray", marker="x", s=25)
left.set_aspect("equal")
left.set_title("${algo === 'hdbscan' ? 'HDBSCAN' : algo === 'optics' ? 'OPTICS' : 'DBSCAN'} (noise = gray crosses)")
${
	algo === 'optics'
		? `right.bar(range(len(reach)), np.where(np.isinf(reach), np.nan, reach), width=1.0)
right.axhline(eps, linestyle="--", color="gray", label="eps")
right.set_xlabel("fixes in OPTICS order")
right.set_ylabel("reachability distance (km)")
right.set_title("Reachability plot")`
		: `right.plot(k_dist)
right.axhline(eps, linestyle="--", color="gray", label="eps")
right.set_xlabel("points, sorted")
right.set_ylabel(f"distance to the {min_samples}th nearest fix (km)")`
}
right.legend()
plt.tight_layout()
plt.show()
`;
