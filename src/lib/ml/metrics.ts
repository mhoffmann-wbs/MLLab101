import type { Matrix } from './linalg.ts';
import type { LabeledPoint } from './types.ts';

/** Feature rows [x1, x2] and labels of 2-D labelled points, the shape every classifier takes. */
export function pointsToXY(points: LabeledPoint[]): { X: Matrix; y: number[] } {
	return { X: points.map((p) => [p.x1, p.x2]), y: points.map((p) => p.label) };
}

/** Share of predictions that equal the true label. */
export function accuracy(yTrue: ArrayLike<number>, yPred: ArrayLike<number>): number {
	let hits = 0;
	for (let i = 0; i < yTrue.length; i++) if (yTrue[i] === yPred[i]) hits++;
	return hits / yTrue.length;
}

/** Index of the largest value; the first one on ties (like numpy's argmax). */
export function argmax(v: ArrayLike<number>): number {
	let best = 0;
	for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
	return best;
}

/** log(1 + e^z) without overflow. */
export function softplus(z: number): number {
	return z > 0 ? z + Math.log1p(Math.exp(-z)) : Math.log1p(Math.exp(z));
}

/** 1 / (1 + e^−z) without overflow. */
export function sigmoid(z: number): number {
	if (z >= 0) return 1 / (1 + Math.exp(-z));
	const e = Math.exp(z);
	return e / (1 + e);
}

/**
 * Mean binary cross-entropy of probabilities p = P(y = 1). Probabilities are clipped to
 * [ε, 1 − ε] with ε = machine epsilon, as in sklearn's `log_loss`.
 */
export function logLoss(yTrue: ArrayLike<number>, p: ArrayLike<number>): number {
	const eps = Number.EPSILON;
	let s = 0;
	for (let i = 0; i < yTrue.length; i++) {
		const q = Math.min(1 - eps, Math.max(eps, p[i]));
		s -= yTrue[i] === 1 ? Math.log(q) : Math.log(1 - q);
	}
	return s / yTrue.length;
}

/** counts[t][p] = number of samples with true class t predicted as p. */
export function confusionMatrix(
	yTrue: ArrayLike<number>,
	yPred: ArrayLike<number>,
	nClasses = 2
): number[][] {
	const m = Array.from({ length: nClasses }, () => new Array<number>(nClasses).fill(0));
	for (let i = 0; i < yTrue.length; i++) m[yTrue[i]][yPred[i]]++;
	return m;
}

/** Number of classes, assuming labels 0…K−1. */
export const classCount = (y: ArrayLike<number>) => Math.max(...Array.from(y)) + 1;
