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
