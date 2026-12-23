import { blobs } from './synthetic.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';

/**
 * Tasting scores (0–10) of two coffee blends, sweetness (x1) and bitterness (x2).
 * Label 0 = morning blend (sweet, mild), 1 = espresso blend (bitter, less sweet).
 * The two clouds are linearly separable with a clear gap, so a hard margin exists.
 */
export const blends: LabeledPoint[] = blobs(31, {
	centers: [
		[3, 6.8],
		[7, 3.4]
	],
	n: 20,
	sd: 0.65
});

/** One awkward espresso sample that tastes like the morning blend: no error-free band exists with it. */
export const blendOutlier: LabeledPoint = { x1: 3.7, x2: 6.2, label: 1 };

/** Plot range of sweetness (x1) and bitterness (x2). */
export const BLEND_BOUNDS: [[number, number], [number, number]] = [
	[0, 10],
	[0, 10]
];
