import { createRng } from '#lib/ml/rng.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';
import { blobs } from './synthetic.ts';

/**
 * Seeds of three plants, measured by length and width (mm). Axis-aligned structure: the first
 * kind is short, the other two are long and differ in width. Overlapping clouds, so a full-depth
 * tree memorises the training seeds but does worse on the held-out ones.
 * Label 0 = poppy, 1 = sesame, 2 = flax.
 */
const CENTERS: [number, number][] = [
	[5.5, 7],
	[9, 4.5],
	[9, 8.5]
];

export const seedsTrain = blobs(21, { centers: CENTERS, n: 20, sd: 1.6 });
export const seedsTest = blobs(22, { centers: CENTERS, n: 30, sd: 1.6 });

/** Plot range of length (x1) and width (x2). */
export const SEED_BOUNDS: [[number, number], [number, number]] = [
	[0, 14],
	[0, 12]
];

/**
 * Photo prints by width and height (cm): label 0 = landscape (wider than tall), 1 = portrait.
 * The true boundary is the diagonal height = width, which a tree can only approximate with a
 * staircase of axis-aligned splits. Near-square prints (|height − width| < 0.5 cm) are left
 * out, so every print has a clear orientation.
 */
function prints(seed: number, n: number): LabeledPoint[] {
	const rng = createRng(seed);
	const out: LabeledPoint[] = [];
	while (out.length < n) {
		const w = Number((6 + 24 * rng.next()).toFixed(1));
		const h = Number((6 + 24 * rng.next()).toFixed(1));
		if (Math.abs(h - w) < 0.5) continue;
		out.push({ x1: w, x2: h, label: h > w ? 1 : 0 });
	}
	return out;
}

export const printsTrain = prints(51, 60);
export const printsTest = prints(52, 80);

/** Plot range of width (x1) and height (x2). */
export const PRINT_BOUNDS: [[number, number], [number, number]] = [
	[0, 32],
	[0, 32]
];
