import { blobs } from '#lib/data/synthetic.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';

/** Leaf length (x1) and width (x2) in cm of two plant varieties; label 0 = variety A, 1 = variety B. */
export type Leaf = LabeledPoint;

export const LENGTH_DOMAIN: [number, number] = [0, 10];
export const WIDTH_DOMAIN: [number, number] = [0, 8];

/**
 * Two overlapping classes in 2-D: variety B has slightly longer and wider leaves than variety A,
 * but the clouds overlap, so no line separates them and the unpenalised logistic fit is finite.
 * Values are rounded to 2 decimals so the Python snippet can list them exactly.
 */
export function leaves(seed = 21, n = 28): Leaf[] {
	const clamp = (v: number, [lo, hi]: [number, number]) =>
		Math.min(hi - 0.2, Math.max(lo + 0.2, v));
	return blobs(seed, {
		centers: [
			[3.8, 3.2],
			[6.0, 4.9]
		],
		n,
		sd: 1.15
	}).map((p) => ({
		x1: clamp(p.x1, LENGTH_DOMAIN),
		x2: clamp(p.x2, WIDTH_DOMAIN),
		label: p.label
	}));
}

/**
 * Three overlapping varieties: A small, B long but narrow, C wide. Every pair overlaps a little,
 * so the unpenalised softmax fit is finite. Label 0 = A, 1 = B, 2 = C; rounded to 2 decimals.
 */
export function leaves3(seed = 23, n = 15): Leaf[] {
	const clamp = (v: number, [lo, hi]: [number, number]) =>
		Math.min(hi - 0.2, Math.max(lo + 0.2, v));
	return blobs(seed, {
		centers: [
			[3.4, 2.8],
			[6.6, 3.2],
			[5.0, 5.6]
		],
		n,
		sd: 1.0
	}).map((p) => ({
		x1: clamp(p.x1, LENGTH_DOMAIN),
		x2: clamp(p.x2, WIDTH_DOMAIN),
		label: p.label
	}));
}
