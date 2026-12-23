import type { Matrix } from './linalg.ts';
import { createRng, type Rng } from './rng.ts';
import type { ModelSpec } from './types.ts';

/**
 * K-Means with Lloyd's algorithm (sklearn `KMeans(algorithm='lloyd')`): assign every point to
 * its nearest centroid, move every centroid to the mean of its points, repeat until no point
 * changes cluster.
 */
export interface KMeansState {
	centroids: Matrix;
	/** Cluster index per point; −1 = not assigned yet. */
	labels: number[];
}

export interface KMeansStep extends KMeansState {
	/** What produced this state: the start, an assignment step or a centroid update. */
	phase: 'init' | 'assign' | 'update';
}

export function sqDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let s = 0;
	for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2;
	return s;
}

/** Index of the nearest centroid; the first one on ties. */
export function nearestCentroid(x: ArrayLike<number>, centroids: Matrix): number {
	let best = 0;
	let bestD = Infinity;
	centroids.forEach((c, k) => {
		const d = sqDistance(x, c);
		if (d < bestD) {
			bestD = d;
			best = k;
		}
	});
	return best;
}

export function assignLabels(X: Matrix, centroids: Matrix): number[] {
	return X.map((x) => nearestCentroid(x, centroids));
}

/** Mean of each cluster's points. A cluster without points keeps its old centroid. */
export function updateCentroids(X: Matrix, labels: ArrayLike<number>, centroids: Matrix): Matrix {
	const p = centroids[0]?.length ?? 0;
	const sums = centroids.map(() => new Array<number>(p).fill(0));
	const counts = new Array<number>(centroids.length).fill(0);
	X.forEach((x, i) => {
		const k = labels[i];
		if (k < 0) return;
		counts[k]++;
		for (let j = 0; j < p; j++) sums[k][j] += x[j];
	});
	return sums.map((s, k) => (counts[k] ? s.map((v) => v / counts[k]) : centroids[k].slice()));
}

/**
 * Sum of squared distances of each point to its centroid. Without `labels`, each point uses the
 * nearest centroid (sklearn's `inertia_`); with `labels`, the cluster it was put in by hand.
 */
export function inertia(X: Matrix, centroids: Matrix, labels?: ArrayLike<number>): number {
	let s = 0;
	X.forEach((x, i) => {
		const k = labels ? labels[i] : nearestCentroid(x, centroids);
		if (k >= 0) s += sqDistance(x, centroids[k]);
	});
	return s;
}

/**
 * Every state of Lloyd's algorithm from `init`: the start, then alternating assign and update
 * steps. It stops after the first assignment that changes no label (that state is the last
 * one), or after `maxIter` updates.
 */
export function kmeansPath(X: Matrix, init: Matrix, maxIter = 100): KMeansStep[] {
	let centroids = init.map((c) => c.slice());
	let labels = X.map(() => -1);
	const path: KMeansStep[] = [{ phase: 'init', centroids, labels }];
	for (let iter = 0; iter <= maxIter; iter++) {
		const next = assignLabels(X, centroids);
		const changed = next.some((k, i) => k !== labels[i]);
		labels = next;
		path.push({ phase: 'assign', centroids, labels });
		if (!changed || iter === maxIter) break;
		centroids = updateCentroids(X, labels, centroids);
		path.push({ phase: 'update', centroids, labels });
	}
	return path;
}

/** Lloyd's algorithm from `init` to convergence. */
export function lloyd(X: Matrix, init: Matrix, maxIter = 300): KMeansState {
	const last = kmeansPath(X, init, maxIter).at(-1)!;
	return { centroids: last.centroids, labels: last.labels };
}

/**
 * Greedy k-means++ start, as in sklearn: the first centroid is a random point; for each further
 * one, 2 + ⌊ln k⌋ candidates are drawn with probability proportional to their squared distance
 * to the nearest centroid so far, and the candidate that lowers the total squared distance most
 * is kept.
 */
export function kmeansPlusPlus(X: Matrix, k: number, rng: Rng): Matrix {
	const trials = 2 + Math.floor(Math.log(k));
	const centroids: Matrix = [X[Math.floor(rng.next() * X.length)].slice()];
	let d2 = X.map((x) => sqDistance(x, centroids[0]));
	while (centroids.length < k) {
		const total = d2.reduce((s, v) => s + v, 0);
		let best = { pick: -1, potential: Infinity, d2 };
		for (let t = 0; t < trials; t++) {
			let r = rng.next() * total;
			let pick = X.length - 1;
			for (let i = 0; i < X.length; i++) {
				r -= d2[i];
				if (r < 0) {
					pick = i;
					break;
				}
			}
			const next = X.map((x, i) => Math.min(d2[i], sqDistance(x, X[pick])));
			const potential = next.reduce((s, v) => s + v, 0);
			if (potential < best.potential) best = { pick, potential, d2: next };
		}
		centroids.push(X[best.pick].slice());
		d2 = best.d2;
	}
	return centroids;
}

/** Best of `nInit` k-means++ restarts (lowest inertia), like sklearn's `n_init`. */
export function fitKMeans(
	X: Matrix,
	k: number,
	{ seed = 0, nInit = 10 }: { seed?: number; nInit?: number } = {}
): KMeansState & { inertia: number } {
	const rng = createRng(seed);
	let best: (KMeansState & { inertia: number }) | null = null;
	for (let r = 0; r < nInit; r++) {
		const fit = lloyd(X, kmeansPlusPlus(X, k, rng));
		const score = inertia(X, fit.centroids);
		if (!best || score < best.inertia) best = { ...fit, inertia: score };
	}
	return best!;
}

/** Inertia of the best fit for each k in 1…kMax: the elbow curve. */
export function elbowCurve(X: Matrix, kMax: number, options?: { seed?: number; nInit?: number }) {
	return Array.from({ length: kMax }, (_, i) => fitKMeans(X, i + 1, options).inertia);
}

/**
 * Mean silhouette (sklearn `silhouette_score`): per point, (b − a) / max(a, b) with a = mean
 * distance to its own cluster and b = mean distance to the nearest other cluster; 0 for points
 * alone in their cluster. Needs at least two clusters.
 */
export function silhouette(X: Matrix, labels: ArrayLike<number>): number {
	const ids = [...new Set(Array.from(labels))];
	if (ids.length < 2) return NaN;
	let total = 0;
	X.forEach((x, i) => {
		const sum = new Map<number, number>();
		const count = new Map<number, number>();
		X.forEach((z, j) => {
			if (i === j) return;
			const k = labels[j];
			sum.set(k, (sum.get(k) ?? 0) + Math.sqrt(sqDistance(x, z)));
			count.set(k, (count.get(k) ?? 0) + 1);
		});
		const own = labels[i];
		if (!count.get(own)) return; // singleton: silhouette 0
		const a = sum.get(own)! / count.get(own)!;
		let b = Infinity;
		for (const k of ids) if (k !== own) b = Math.min(b, sum.get(k)! / count.get(k)!);
		total += (b - a) / Math.max(a, b);
	});
	return total / X.length;
}

/** K-Means as a `ModelSpec`; the data carries k. */
export const kmeans = {
	loss: (centroids: Matrix, data: { X: Matrix; k: number }) => inertia(data.X, centroids),
	fit: (data: { X: Matrix; k: number }) => fitKMeans(data.X, data.k).centroids,
	path: (data: { X: Matrix; k: number }, start: Matrix, options?: { maxIter?: number }) =>
		kmeansPath(data.X, start, options?.maxIter).map((s) => s.centroids)
} satisfies ModelSpec<Matrix, { X: Matrix; k: number }, { maxIter?: number }>;

/**
 * Adjusted Rand index (sklearn `adjusted_rand_score`): agreement of two clusterings of the same
 * points, 1 for the same partition (whatever the numbering), about 0 for a random one.
 */
export function adjustedRandIndex(a: ArrayLike<number>, b: ArrayLike<number>): number {
	const n = a.length;
	const pairs = (m: number) => (m * (m - 1)) / 2;
	const table = new Map<string, number>();
	const rows = new Map<number, number>();
	const cols = new Map<number, number>();
	for (let i = 0; i < n; i++) {
		const key = `${a[i]},${b[i]}`;
		table.set(key, (table.get(key) ?? 0) + 1);
		rows.set(a[i], (rows.get(a[i]) ?? 0) + 1);
		cols.set(b[i], (cols.get(b[i]) ?? 0) + 1);
	}
	// sklearn's special cases: one cluster each, or every point alone in both
	if ((rows.size === 1 && cols.size === 1) || (rows.size === n && cols.size === n)) return 1;
	let index = 0;
	for (const v of table.values()) index += pairs(v);
	let sumA = 0;
	let sumB = 0;
	for (const v of rows.values()) sumA += pairs(v);
	for (const v of cols.values()) sumB += pairs(v);
	const expected = (sumA * sumB) / pairs(n);
	const max = (sumA + sumB) / 2;
	return max === expected ? 0 : (index - expected) / (max - expected);
}
