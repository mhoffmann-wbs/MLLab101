import type { ModelId, Settings, View } from './playground.ts';

export interface Params {
	view: View;
	X: number[][];
	/** Part of the shape per point (−1 = added noise); null when the shape has no parts. */
	truth: number[] | null;
	settings: Settings;
}

const MODELS: Record<ModelId, { name: string; make: (s: Settings) => string }> = {
	kmeans: { name: 'K-Means', make: (s) => `KMeans(n_clusters=${s.k}, n_init=10, random_state=0)` },
	dbscan: { name: 'DBSCAN', make: (s) => `DBSCAN(eps=${s.eps}, min_samples=${s.minSamples})` },
	hierarchical: {
		name: 'Hierarchical',
		make: (s) => `AgglomerativeClustering(n_clusters=${s.k}, linkage="${s.linkage}")`
	},
	gmm: {
		name: 'Gaussian mixture',
		make: (s) => `GaussianMixture(n_components=${s.k}, random_state=0)`
	},
	meanshift: { name: 'Mean shift', make: (s) => `MeanShift(bandwidth=${s.bandwidth})` },
	spectral: {
		name: 'Spectral',
		make: (s) =>
			`SpectralClustering(n_clusters=${s.k}, affinity="nearest_neighbors", n_neighbors=${s.nNeighbors}, random_state=0)`
	},
	birch: { name: 'BIRCH', make: (s) => `Birch(threshold=${s.threshold}, n_clusters=${s.k})` }
};
const ORDER: ModelId[] = [
	'kmeans',
	'dbscan',
	'hierarchical',
	'gmm',
	'meanshift',
	'spectral',
	'birch'
];

/** Rows of numbers, wrapped so the snippet stays readable. */
function wrap(items: string[], perLine: number, indent = '    '): string {
	const lines: string[] = [];
	for (let i = 0; i < items.length; i += perLine)
		lines.push(indent + items.slice(i, i + perLine).join(', '));
	return lines.join(',\n');
}

export function python({ view, X, truth, settings }: Params): string {
	const models = view === 'compare' ? ORDER : [view];
	const classes = [
		...new Set(
			models.map((m) =>
				m === 'gmm'
					? 'from sklearn.mixture import GaussianMixture'
					: `from sklearn.cluster import ${MODELS[m].make(settings).split('(')[0]}`
			)
		)
	];
	const score = truth
		? 'from sklearn.metrics import adjusted_rand_score'
		: 'from sklearn.metrics import silhouette_score';
	const data = `X = np.array([\n${wrap(
		X.map(([x, y]) => `[${x}, ${y}]`),
		6
	)}\n])`;
	const truthLine = truth
		? `
# The part of the shape each point belongs to; −1 = added noise, scored as one more part
truth = np.array([${truth.join(', ')}])
truth[truth == -1] = truth.max() + 1
`
		: '';
	const scoreFn = truth
		? `def score(labels):
    return adjusted_rand_score(truth, labels)  # 1 = exactly the parts, 0 = chance`
		: `def score(labels):
    keep = labels >= 0  # DBSCAN noise left out
    return silhouette_score(X[keep], labels[keep]) if len(set(labels[keep])) > 1 else float("nan")`;
	const fits = models
		.map((m) => `    "${MODELS[m].name}": ${MODELS[m].make(settings)},`)
		.join('\n');
	const plot =
		models.length > 1
			? `fig, axes = plt.subplots(2, 4, figsize=(12, 6.5))
for ax in axes.flat:
    ax.axis("off")
for ax, (name, labels) in zip(axes.flat, results.items()):
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=8)
    ax.set_title(f"{name}: {score(labels):.2f}")
    ax.set_aspect("equal")
plt.tight_layout()
plt.show()`
			: `name, labels = next(iter(results.items()))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="tab10", s=10)
plt.title(f"{name}: {score(labels):.2f}")
plt.gca().set_aspect("equal")
plt.show()`;
	return `import numpy as np
import matplotlib.pyplot as plt
${classes.join('\n')}
${score}

# The points shown above (${X.length} of them)
${data}
${truthLine}
${scoreFn}

models = {
${fits}
}
results = {}
for name, model in models.items():
    labels = model.fit_predict(X)
    results[name] = labels
    n_clusters = len(set(labels) - {-1})
    print(f"{name:17s} {n_clusters} clusters, score {score(labels):.2f}")

${plot}
`;
}
