import { createRng } from '#lib/ml/rng.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';
import { moons } from './synthetic.ts';

/** `moons` lists points along the curves; a seeded shuffle keeps unshuffled CV folds from being spatial blocks. */
function shuffled(points: LabeledPoint[], seed: number): LabeledPoint[] {
	const rng = createRng(seed);
	const out = [...points];
	for (let i = out.length - 1; i > 0; i--) {
		const j = Math.floor(rng.next() * (i + 1));
		[out[i], out[j]] = [out[j], out[i]];
	}
	return out;
}

/**
 * Two interleaving half moons for the hyperparameter search: 80 training points (40 per
 * class), searched by cross-validation, and 100 held-out test points from the same shape.
 * Both lists are in random order.
 */
export const crescentsTrain = shuffled(moons(43, { n: 40, noise: 0.3 }), 149);
export const crescentsTest = shuffled(moons(44, { n: 50, noise: 0.3 }), 144);

/** Plot range of x1 and x2. */
export const CRESCENT_BOUNDS: [[number, number], [number, number]] = [
	[-2, 3],
	[-1.5, 2]
];
