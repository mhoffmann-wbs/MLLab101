import type { Matrix } from './linalg.ts';

/**
 * Internal cluster validity scores: they judge a grouping from the points alone, without true
 * labels. Labels may be any integers; every distinct value is one cluster.
 */

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => {
	let s = 0;
	for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2;
	return Math.sqrt(s);
};

/** The distinct cluster ids in order of first appearance. */
export function clusterIds(labels: ArrayLike<number>): number[] {
	return [...new Set(Array.from(labels))];
}

/** Mean of each cluster's points, keyed by cluster id. */
export function clusterMeans(X: Matrix, labels: ArrayLike<number>): Map<number, number[]> {
	const p = X[0]?.length ?? 0;
	const sums = new Map<number, number[]>();
	const counts = new Map<number, number>();
	X.forEach((x, i) => {
		const k = labels[i];
		const s = sums.get(k) ?? new Array<number>(p).fill(0);
		for (let j = 0; j < p; j++) s[j] += x[j];
		sums.set(k, s);
		counts.set(k, (counts.get(k) ?? 0) + 1);
	});
	for (const [k, s] of sums)
		sums.set(
			k,
			s.map((v) => v / counts.get(k)!)
		);
	return sums;
}

/** Sum of squared distances of each point to the mean of its own cluster (the inertia of a grouping). */
export function withinSS(X: Matrix, labels: ArrayLike<number>): number {
	const means = clusterMeans(X, labels);
	let s = 0;
	X.forEach((x, i) => (s += dist(x, means.get(labels[i])!) ** 2));
	return s;
}

export interface SilhouettePart {
	/** Mean distance to the other points of its own cluster. */
	a: number;
	/** Mean distance to the points of the nearest other cluster. */
	b: number;
	/** Id of that nearest other cluster. */
	nearest: number;
	/** (b − a) / max(a, b); 0 for a point alone in its cluster. */
	s: number;
}

/** a, b and s per point, as in sklearn's `silhouette_samples`. Needs at least two clusters. */
export function silhouetteParts(X: Matrix, labels: ArrayLike<number>): SilhouettePart[] {
	const ids = clusterIds(labels);
	if (ids.length < 2) return X.map(() => ({ a: NaN, b: NaN, nearest: -1, s: NaN }));
	return X.map((x, i) => {
		const sum = new Map<number, number>();
		const count = new Map<number, number>();
		X.forEach((z, j) => {
			if (i === j) return;
			const k = labels[j];
			sum.set(k, (sum.get(k) ?? 0) + dist(x, z));
			count.set(k, (count.get(k) ?? 0) + 1);
		});
		const own = labels[i];
		let b = Infinity;
		let nearest = -1;
		for (const k of ids) {
			if (k === own) continue;
			const m = sum.get(k)! / count.get(k)!;
			if (m < b) {
				b = m;
				nearest = k;
			}
		}
		if (!count.get(own)) return { a: 0, b, nearest, s: 0 };
		const a = sum.get(own)! / count.get(own)!;
		const top = Math.max(a, b);
		return { a, b, nearest, s: top > 0 ? (b - a) / top : 0 };
	});
}

/** Silhouette value per point (sklearn `silhouette_samples`). */
export function silhouetteSamples(X: Matrix, labels: ArrayLike<number>): number[] {
	return silhouetteParts(X, labels).map((p) => p.s);
}

export interface CalinskiHarabaszParts {
	/** Between-cluster spread: Σ n_j ‖μ_j − μ‖². */
	between: number;
	/** Within-cluster spread: the inertia of the grouping. */
	within: number;
	n: number;
	k: number;
	/** The overall mean μ. */
	mean: number[];
	/** (B / (k − 1)) / (W / (n − k)); NaN for k < 2 or k ≥ n, 1 when W = 0 (as sklearn). */
	score: number;
}

/** The pieces of the Calinski–Harabasz index. */
export function calinskiHarabaszParts(X: Matrix, labels: ArrayLike<number>): CalinskiHarabaszParts {
	const n = X.length;
	const ids = clusterIds(labels);
	const k = ids.length;
	const means = clusterMeans(X, labels);
	const mean = clusterMeans(
		X,
		X.map(() => 0)
	).get(0)!;
	const counts = new Map<number, number>();
	for (let i = 0; i < n; i++) counts.set(labels[i], (counts.get(labels[i]) ?? 0) + 1);
	let between = 0;
	for (const id of ids) between += counts.get(id)! * dist(means.get(id)!, mean) ** 2;
	const within = withinSS(X, labels);
	const score = k < 2 || k >= n ? NaN : within === 0 ? 1 : (between * (n - k)) / (within * (k - 1));
	return { between, within, n, k, mean, score };
}

/**
 * Calinski–Harabasz index (sklearn `calinski_harabasz_score`): spread between the cluster means
 * over spread within the clusters, each divided by its degrees of freedom. Higher is better.
 */
export function calinskiHarabasz(X: Matrix, labels: ArrayLike<number>): number {
	return calinskiHarabaszParts(X, labels).score;
}

export interface DaviesBouldinCluster {
	id: number;
	/** Mean distance of the cluster's points to its mean. */
	spread: number;
	/** The other cluster with the worst (largest) ratio; −1 if there is none. */
	worst: number;
	/** (spread_i + spread_worst) / distance between the two means. */
	ratio: number;
}

/** Per cluster: its spread, its worst neighbour and that ratio; plus the index (their mean). */
export function daviesBouldinParts(
	X: Matrix,
	labels: ArrayLike<number>
): { clusters: DaviesBouldinCluster[]; score: number } {
	const ids = clusterIds(labels);
	const means = clusterMeans(X, labels);
	const sum = new Map<number, number>();
	const counts = new Map<number, number>();
	X.forEach((x, i) => {
		const k = labels[i];
		sum.set(k, (sum.get(k) ?? 0) + dist(x, means.get(k)!));
		counts.set(k, (counts.get(k) ?? 0) + 1);
	});
	const spread = (id: number) => sum.get(id)! / counts.get(id)!;
	let gapsAllZero = true;
	const clusters = ids.map((id) => {
		let worst = -1;
		let ratio = 0;
		for (const j of ids) {
			if (j === id) continue;
			const d = dist(means.get(id)!, means.get(j)!);
			if (d === 0) continue; // sklearn: coinciding means count as infinitely far apart
			gapsAllZero = false;
			const r = (spread(id) + spread(j)) / d;
			if (worst < 0 || r > ratio) {
				worst = j;
				ratio = r;
			}
		}
		return { id, spread: spread(id), worst, ratio };
	});
	const score =
		ids.length < 2
			? NaN
			: clusters.every((c) => c.spread === 0) || gapsAllZero
				? 0
				: clusters.reduce((t, c) => t + c.ratio, 0) / ids.length;
	return { clusters, score };
}

/**
 * Davies–Bouldin index (sklearn `davies_bouldin_score`): for each cluster, the worst ratio
 * (spread_i + spread_j) / distance between the means, averaged over the clusters. Spread = mean
 * distance of the points to their mean. Lower is better; 0 is the minimum.
 */
export function daviesBouldin(X: Matrix, labels: ArrayLike<number>): number {
	return daviesBouldinParts(X, labels).score;
}

/**
 * Renumber `labels` (ids 0…k−1) so that they agree with `reference` on as many points as
 * possible; ids without a partner get the remaining numbers. Keeps cluster colours stable when a
 * clustering is refitted. Tries every assignment, so k should stay small (≤ 7).
 */
export function matchLabels(reference: ArrayLike<number>, labels: ArrayLike<number>): number[] {
	const k = Math.max(...Array.from(labels)) + 1;
	const m = Math.max(k, Math.max(...Array.from(reference)) + 1);
	const overlap = Array.from({ length: k }, () => new Array<number>(m).fill(0));
	for (let i = 0; i < labels.length; i++) if (reference[i] >= 0) overlap[labels[i]][reference[i]]++;
	let best = { score: -1, map: [] as number[] };
	const used = new Array<boolean>(m).fill(false);
	const map: number[] = [];
	(function search(j: number, score: number) {
		if (j === k) {
			if (score > best.score) best = { score, map: map.slice() };
			return;
		}
		for (let c = 0; c < m; c++) {
			if (used[c]) continue;
			used[c] = true;
			map[j] = c;
			search(j + 1, score + overlap[j][c]);
			used[c] = false;
		}
	})(0, 0);
	return Array.from(labels, (l) => best.map[l]);
}

// --- External scores: a grouping against known true groups --------------------------------

/**
 * Contingency table: `table[r][c]` counts the points in true group `rows[r]` and cluster
 * `cols[c]` (`sklearn.metrics.cluster.contingency_matrix`, ids sorted).
 */
export function contingency(
	truth: ArrayLike<number>,
	labels: ArrayLike<number>
): { rows: number[]; cols: number[]; table: number[][] } {
	const rows = [...new Set(Array.from(truth))].sort((a, b) => a - b);
	const cols = [...new Set(Array.from(labels))].sort((a, b) => a - b);
	const table = rows.map(() => new Array<number>(cols.length).fill(0));
	for (let i = 0; i < truth.length; i++) table[rows.indexOf(truth[i])][cols.indexOf(labels[i])]++;
	return { rows, cols, table };
}

const pairs = (m: number) => (m * (m - 1)) / 2;

/** Rand index (`rand_score`): share of point pairs on which both groupings agree (same / different). */
export function randIndex(truth: ArrayLike<number>, labels: ArrayLike<number>): number {
	const n = truth.length;
	if (n < 2) return 1;
	const { table } = contingency(truth, labels);
	let same = 0;
	let rowPairs = 0;
	const colSums = new Array<number>(table[0].length).fill(0);
	for (const row of table) {
		let r = 0;
		row.forEach((v, c) => {
			same += pairs(v);
			r += v;
			colSums[c] += v;
		});
		rowPairs += pairs(r);
	}
	const colPairs = colSums.reduce((s, v) => s + pairs(v), 0);
	// agreeing pairs = together in both + apart in both
	return (pairs(n) + 2 * same - rowPairs - colPairs) / pairs(n);
}

const entropy = (counts: number[], n: number) =>
	counts.reduce((s, v) => (v > 0 ? s - (v / n) * Math.log(v / n) : s), 0);

/** Entropies of both groupings and their mutual information (natural log). */
export function informationParts(truth: ArrayLike<number>, labels: ArrayLike<number>) {
	const n = truth.length;
	const { table } = contingency(truth, labels);
	const rowSums = table.map((r) => r.reduce((a, b) => a + b, 0));
	const colSums = table[0].map((_, c) => table.reduce((s, r) => s + r[c], 0));
	let mi = 0;
	table.forEach((row, r) =>
		row.forEach((v, c) => {
			if (v > 0) mi += (v / n) * Math.log((n * v) / (rowSums[r] * colSums[c]));
		})
	);
	return { hTruth: entropy(rowSums, n), hLabels: entropy(colSums, n), mi: Math.max(mi, 0) };
}

/**
 * Normalised mutual information with the arithmetic mean of both entropies, sklearn's default
 * (`normalized_mutual_info_score`). It equals the V-measure. 1 when both groupings are the same.
 */
export function normalizedMutualInfo(truth: ArrayLike<number>, labels: ArrayLike<number>): number {
	const { hTruth, hLabels, mi } = informationParts(truth, labels);
	if (hTruth === 0 && hLabels === 0) return 1;
	const denom = (hTruth + hLabels) / 2;
	return denom === 0 ? 0 : mi / denom;
}

/**
 * Homogeneity (each cluster holds one true group only) and completeness (each true group sits in
 * one cluster), as in `homogeneity_completeness_v_measure`.
 */
export function homogeneityCompleteness(truth: ArrayLike<number>, labels: ArrayLike<number>) {
	const { hTruth, hLabels, mi } = informationParts(truth, labels);
	return {
		homogeneity: hTruth === 0 ? 1 : mi / hTruth,
		completeness: hLabels === 0 ? 1 : mi / hLabels
	};
}
