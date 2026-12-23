import { createRng } from '#lib/ml/rng.ts';
import { blobs } from './synthetic.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';

/**
 * Three bird species measured by wing length (cm) and beak length (mm). Both features have a
 * similar range, so Euclidean distance treats them about equally. The classes overlap a little.
 */
export const BIRD_CLASSES = [
	{ en: 'Finch', de: 'Fink' },
	{ en: 'Starling', de: 'Star' },
	{ en: 'Thrush', de: 'Drossel' }
] as const;

export const WING_DOMAIN: [number, number] = [4, 30];
export const BEAK_DOMAIN: [number, number] = [2, 28];

const CENTERS: [number, number][] = [
	[11, 11],
	[16, 18],
	[21, 12]
];

/** 18 labelled birds per species: the training data. */
export function birds(): LabeledPoint[] {
	return blobs(29, { centers: CENTERS, n: 18, sd: 3.0 });
}

/** Nine new birds with known species, three per class, interleaved so the order gives nothing away. */
export function newBirds(): LabeledPoint[] {
	const raw = blobs(21, { centers: CENTERS, n: 3, sd: 3.0 });
	return [0, 3, 6, 1, 4, 7, 2, 5, 8].map((i) => raw[i]);
}

/**
 * The same three species measured by wing length (cm) and body weight (g). Wing length separates
 * finches from thrushes; weight separates starlings from both. In raw units a gram counts as much
 * as a centimetre, and weight spreads over about twenty times the range, so an unscaled distance
 * sees almost only the weight.
 */
export const WEIGHT_WING_DOMAIN: [number, number] = [5, 19];
export const WEIGHT_DOMAIN: [number, number] = [0, 200];

const WEIGHT_CENTERS: [number, number][] = [
	[9, 70],
	[13, 125],
	[14.5, 72]
];

function weighed(seed: number, n: number): LabeledPoint[] {
	const rng = createRng(seed);
	return WEIGHT_CENTERS.flatMap(([wing, weight], label) =>
		Array.from({ length: n }, () => ({
			x1: Number(rng.normal(wing, 1.1).toFixed(1)),
			x2: Math.round(rng.normal(weight, 22)),
			label
		}))
	);
}

/** 18 birds per species with wing length (cm) and weight (g): the training data. */
export const weighedBirds = (): LabeledPoint[] => weighed(41, 18);

/** Nine new weighed birds, three per species, interleaved. */
export function newWeighedBirds(): LabeledPoint[] {
	const raw = weighed(45, 3);
	return [0, 3, 6, 1, 4, 7, 2, 5, 8].map((i) => raw[i]);
}
