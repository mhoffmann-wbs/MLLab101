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
