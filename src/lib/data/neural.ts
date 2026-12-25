import type { LabeledPoint } from '#lib/ml/types.ts';
import { createRng } from '#lib/ml/rng.ts';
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
 * The same belt, but the scale reports each fruit's weight in grams (x1) next to its yellowness
 * (x2, 0–10): 12 limes around 65 g, then 12 lemons around 125 g. Weight spreads about 20× as much
 * as yellowness and sits around 94 g, far from 0, so the raw perceptron rule needs thousands of
 * epochs while on standardised features it is done after a few.
 */
export const citrusGrams: LabeledPoint[] = (() => {
	const rng = createRng(61);
	return [
		[65, 12, 3.2],
		[125, 18, 6.8]
	].flatMap(([g, sd, c], label) =>
		Array.from({ length: 12 }, () => ({
			x1: Math.round(rng.normal(g, sd)),
			x2: Math.round(rng.normal(c, 0.7) * 10) / 10,
			label
		}))
	);
})();

export const CITRUS_GRAMS_BOUNDS: [[number, number], [number, number]] = [
	[30, 180],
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

/** Radius in metres of the circle the sprinkler waters. */
export const SPRINKLER_RADIUS = 3.5;

/**
 * Soil-moisture sensors on a square lawn of 10 × 10 m with a sprinkler in the middle, which waters
 * a circle of radius 3.5 m. x1 and x2 are metres east and north of the sprinkler (−5 to 5, one
 * decimal), label 1 = wet (inside the circle), 0 = dry. About 38 % of the lawn is wet.
 */
export function sprinklerSensors(seed: number, n: number): LabeledPoint[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const x1 = Math.round((rng.next() * 10 - 5) * 10) / 10;
		const x2 = Math.round((rng.next() * 10 - 5) * 10) / 10;
		return { x1, x2, label: Math.hypot(x1, x2) < SPRINKLER_RADIUS ? 1 : 0 };
	});
}

/** 100 sensors to train on (43 wet) and 200 new ones to test on. */
export const sprinklerTrain = sprinklerSensors(7, 100);
export const sprinklerTest = sprinklerSensors(107, 200);

export const SPRINKLER_BOUNDS: [[number, number], [number, number]] = [
	[-5, 5],
	[-5, 5]
];
