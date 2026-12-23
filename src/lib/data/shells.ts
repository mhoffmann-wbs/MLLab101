import { createRng } from '#lib/ml/rng.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';

/**
 * Two kinds of shells measured by length (x1, mm) and width (x2, mm). Mussels are long and
 * narrow, cockles rounder. Within each kind, a bigger shell is both longer and wider, so
 * the two measurements are strongly correlated inside a class: the clouds are tilted ellipses.
 * Gaussian naive Bayes ignores that tilt and models each class with upright bells.
 */
export const SHELL_CLASSES = [
	{ en: 'Cockle', de: 'Herzmuschel' },
	{ en: 'Mussel', de: 'Miesmuschel' }
] as const;

export const SHELL_LENGTH_DOMAIN: [number, number] = [20, 70];
export const SHELL_WIDTH_DOMAIN: [number, number] = [10, 50];

/** Per kind: mean length, sd of length, width/length ratio, sd of the width around that ratio. */
const KINDS = [
	{ length: 40, sd: 6, ratio: 0.8, noise: 2.2 },
	{ length: 48, sd: 8, ratio: 0.55, noise: 2.2 }
];

function shells(seed: number, n: number): LabeledPoint[] {
	const rng = createRng(seed);
	const out: LabeledPoint[] = [];
	for (let i = 0; i < n; i++)
		KINDS.forEach((k, label) => {
			const length = rng.normal(k.length, k.sd);
			const width = k.ratio * length + rng.normal(0, k.noise);
			out.push({ x1: Number(length.toFixed(1)), x2: Number(width.toFixed(1)), label });
		});
	return out;
}

/** 25 shells of each kind, alternating: the training data. */
export const shellsTrain = shells(71, 25);
/** 20 new shells of each kind: the test data. */
export const shellsTest = shells(171, 20);
