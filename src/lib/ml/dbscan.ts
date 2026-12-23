import { sqDistance } from './kmeans.ts';
import type { Matrix } from './linalg.ts';

/**
 * DBSCAN (sklearn `DBSCAN`, Euclidean). A point is a *core* point if at least `minSamples`
 * points, itself included, lie within distance `eps`. Clusters grow from core points through
 * their neighbourhoods; non-core points reached that way are *border* points, the rest *noise*
 * (label −1). Clusters are numbered in the order of their first core point, as in sklearn.
 */
export type PointKind = 'core' | 'border' | 'noise';

export interface DbscanResult {
	labels: number[];
	kinds: PointKind[];
}

/** One labelling event of the expansion, in the order DBSCAN makes it. */
export interface DbscanEvent {
	index: number;
	label: number;
	kind: PointKind;
}

/** Indices within `eps` of each point (itself included). */
export function epsNeighborhoods(X: Matrix, eps: number): number[][] {
	const e2 = eps * eps;
	return X.map((x) => {
		const out: number[] = [];
		X.forEach((z, j) => {
			if (sqDistance(x, z) <= e2) out.push(j);
		});
		return out;
	});
}

/**
 * The expansion step by step: each event labels one point. Seeds are scanned in index order;
 * a new cluster starts at the first unlabelled core point and grows breadth-first. Points that
 * no cluster reaches come last, as noise.
 */
export function dbscanEvents(X: Matrix, eps: number, minSamples: number): DbscanEvent[] {
	const hood = epsNeighborhoods(X, eps);
	const isCore = hood.map((h) => h.length >= minSamples);
	const labels = X.map(() => -1);
	const events: DbscanEvent[] = [];
	let cluster = 0;
	for (let seed = 0; seed < X.length; seed++) {
		if (labels[seed] !== -1 || !isCore[seed]) continue;
		labels[seed] = cluster;
		events.push({ index: seed, label: cluster, kind: 'core' });
		const queue = [seed];
		while (queue.length) {
			const p = queue.shift()!;
			for (const q of hood[p]) {
				if (labels[q] !== -1) continue;
				labels[q] = cluster;
				events.push({ index: q, label: cluster, kind: isCore[q] ? 'core' : 'border' });
				if (isCore[q]) queue.push(q);
			}
		}
		cluster++;
	}
	labels.forEach((l, i) => {
		if (l === -1) events.push({ index: i, label: -1, kind: 'noise' });
	});
	return events;
}

export function dbscan(X: Matrix, eps: number, minSamples: number): DbscanResult {
	const labels = X.map(() => -1);
	const kinds = X.map((): PointKind => 'noise');
	for (const e of dbscanEvents(X, eps, minSamples)) {
		labels[e.index] = e.label;
		kinds[e.index] = e.kind;
	}
	return { labels, kinds };
}

/**
 * Distance from each point to its k-th nearest point, counting the point itself as the first
 * (sklearn `NearestNeighbors(n_neighbors=k).kneighbors(X)` on the training data). With
 * k = minSamples, a point is core exactly when this distance is ≤ eps.
 */
export function kDistances(X: Matrix, k: number): number[] {
	return X.map((x) => {
		const d = X.map((z) => sqDistance(x, z)).sort((a, b) => a - b);
		return Math.sqrt(d[Math.min(k, X.length) - 1]);
	});
}
