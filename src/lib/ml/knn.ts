import type { Matrix } from './linalg.ts';
import { standardize } from './linear.ts';
import { argmax } from './metrics.ts';

/**
 * k-nearest neighbours with uniform votes (sklearn `KNeighborsClassifier(weights='uniform')`),
 * Euclidean by default. There is no fit: the training data is the model.
 */
export interface Neighbor {
	index: number;
	distance: number;
}

/** A distance between two rows. */
export type DistanceFn = (a: ArrayLike<number>, b: ArrayLike<number>) => number;

/** Euclidean (straight-line) distance, sklearn's default `metric='minkowski', p=2`. */
export function distance(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let s = 0;
	for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2;
	return Math.sqrt(s);
}

/** Manhattan (city-block) distance: the sum of the absolute differences (`metric='manhattan'`). */
export function manhattan(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let s = 0;
	for (let j = 0; j < a.length; j++) s += Math.abs(a[j] - b[j]);
	return s;
}

/** Chebyshev distance: the largest absolute difference in any one feature (`metric='chebyshev'`). */
export function chebyshev(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let m = 0;
	for (let j = 0; j < a.length; j++) m = Math.max(m, Math.abs(a[j] - b[j]));
	return m;
}

/** Minkowski distance (Σ |aⱼ − bⱼ|ᵖ)^(1/p), p ≥ 1: Manhattan at p = 1, Euclidean at p = 2. */
export function minkowski(p: number): DistanceFn {
	if (p === 1) return manhattan;
	if (p === 2) return distance;
	if (p === Infinity) return chebyshev;
	return (a, b) => {
		let s = 0;
		for (let j = 0; j < a.length; j++) s += Math.abs(a[j] - b[j]) ** p;
		return s ** (1 / p);
	};
}

/**
 * Cosine distance 1 − cos(angle between a and b), from 0 (same direction) to 2 (opposite). Only
 * the direction from the origin counts, not the length. A zero row has similarity 0 to
 * everything, as in sklearn's `cosine_distances`.
 */
export function cosineDistance(a: ArrayLike<number>, b: ArrayLike<number>): number {
	let ab = 0;
	let aa = 0;
	let bb = 0;
	for (let j = 0; j < a.length; j++) {
		ab += a[j] * b[j];
		aa += a[j] * a[j];
		bb += b[j] * b[j];
	}
	if (aa === 0 || bb === 0) return 1;
	return 1 - ab / Math.sqrt(aa * bb);
}

export type Metric = 'euclidean' | 'manhattan' | 'chebyshev' | 'minkowski' | 'cosine';

/** The distance function for an sklearn `metric` name (`p` only for `'minkowski'`). */
export function metricFn(metric: Metric, p = 2): DistanceFn {
	switch (metric) {
		case 'euclidean':
			return distance;
		case 'manhattan':
			return manhattan;
		case 'chebyshev':
			return chebyshev;
		case 'minkowski':
			return minkowski(p);
		case 'cosine':
			return cosineDistance;
	}
}

/**
 * The k training rows closest to `query`, nearest first; equal distances keep the training
 * order. `exclude` leaves one row out (leave-one-out scoring of the training data).
 */
export function neighbors(
	X: Matrix,
	query: ArrayLike<number>,
	k: number,
	exclude = -1,
	dist: DistanceFn = distance
): Neighbor[] {
	const all: Neighbor[] = [];
	for (let i = 0; i < X.length; i++) {
		if (i !== exclude) all.push({ index: i, distance: dist(X[i], query) });
	}
	all.sort((a, b) => a.distance - b.distance || a.index - b.index);
	return all.slice(0, k);
}

/** Votes per class among the k nearest neighbours. */
export function knnVotes(
	X: Matrix,
	y: ArrayLike<number>,
	query: ArrayLike<number>,
	k: number,
	nClasses: number,
	exclude = -1
): number[] {
	const votes = new Array<number>(nClasses).fill(0);
	for (const nb of neighbors(X, query, k, exclude)) votes[y[nb.index]]++;
	return votes;
}

/** Share of the k votes per class (sklearn `predict_proba`). */
export function knnProba(
	X: Matrix,
	y: ArrayLike<number>,
	query: ArrayLike<number>,
	k: number,
	nClasses: number
): number[] {
	const votes = knnVotes(X, y, query, k, nClasses);
	const total = votes.reduce((s, v) => s + v, 0);
	return votes.map((v) => v / total);
}

/** Majority vote; a tie goes to the smallest class label, as in sklearn. */
export function knnPredict(
	X: Matrix,
	y: ArrayLike<number>,
	query: ArrayLike<number>,
	k: number,
	nClasses: number
): number {
	return argmax(knnVotes(X, y, query, k, nClasses));
}

/**
 * Accuracy of each training point predicted from all the *other* points (leave-one-out).
 * Scoring the training points with themselves included would make k = 1 look perfect.
 */
export function knnLeaveOneOut(
	X: Matrix,
	y: ArrayLike<number>,
	k: number,
	nClasses: number,
	{ scaled = false }: { scaled?: boolean } = {}
) {
	let hits = 0;
	for (let i = 0; i < X.length; i++) {
		if (!scaled) {
			if (argmax(knnVotes(X, y, X[i], k, nClasses, i)) === y[i]) hits++;
			continue;
		}
		// make_pipeline(StandardScaler(), KNeighborsClassifier()): the scaler is refitted on the
		// n − 1 training rows of each fold, and the left-out row is scaled with their statistics.
		const rest = X.filter((_, j) => j !== i);
		const restY = Array.from(y).filter((_, j) => j !== i);
		const fit = standardize(rest);
		const q = standardize([X[i]], fit).Z[0];
		if (argmax(knnVotes(fit.Z, restY, q, k, nClasses)) === y[i]) hits++;
	}
	return hits / X.length;
}
