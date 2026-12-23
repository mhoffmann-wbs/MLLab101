import type { LabeledPoint } from '#lib/ml/types.ts';
import { blobs } from './synthetic.ts';

/**
 * Fruit on a sorting belt, measured by size (x1, cm) and yellowness (x2, 0–10).
 * Label 0 = lime (small, green), 1 = lemon (larger, yellow). The two groups can be separated by
 * a straight line, so the perceptron rule is guaranteed to stop.
 */
export const citrus: LabeledPoint[] = blobs(64, {
	centers: [
		[4.8, 3.2],
		[7.2, 6.8]
	],
	n: 12,
	sd: 0.7
});

/** Plot range of size (x1) and yellowness (x2). */
export const CITRUS_BOUNDS: [[number, number], [number, number]] = [
	[2, 10],
	[0, 10]
];

/**
 * A stairwell light with a switch at the bottom (x1) and one at the top (x2), 0 = down, 1 = up.
 * Flipping either switch toggles the light, so it is on (1) when exactly one switch is up:
 * the XOR function. No single straight line separates on from off.
 */
export const stairwell: LabeledPoint[] = [
	{ x1: 0, x2: 0, label: 0 },
	{ x1: 0, x2: 1, label: 1 },
	{ x1: 1, x2: 0, label: 1 },
	{ x1: 1, x2: 1, label: 0 }
];

export const STAIRWELL_BOUNDS: [[number, number], [number, number]] = [
	[-0.5, 1.5],
	[-0.5, 1.5]
];
