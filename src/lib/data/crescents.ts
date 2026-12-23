import { moons } from './synthetic.ts';

/**
 * Two interleaving half moons for the hyperparameter search: 80 training points (40 per
 * class), searched by cross-validation, and 100 held-out test points from the same shape.
 */
export const crescentsTrain = moons(43, { n: 40, noise: 0.3 });
export const crescentsTest = moons(44, { n: 50, noise: 0.3 });

/** Plot range of x1 and x2. */
export const CRESCENT_BOUNDS: [[number, number], [number, number]] = [
	[-2, 3],
	[-1.5, 2]
];
