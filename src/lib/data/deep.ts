import { createRng } from '#lib/ml/rng.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';

/**
 * Datasets for the deep-learning chapter.
 *
 * Tidal flat: spots on a mudflat, x1 = along the shore and x2 = inland, both in hundreds of metres
 * (two decimals). Label 1 = flooded at high tide, 0 = stays dry. The high-water line wiggles,
 * x2 = 0.5 + 0.35·sin(2.2·x1), and is not sharp: P(dry) = σ(4 · (x2 − line)), so spots near the
 * line go either way. Sixty spots are too few for a 2-24-24-1 network, which learns the noise
 * after a few dozen epochs: the chapter's overfitting example.
 */
export const tideLine = (x1: number) => 0.5 + 0.35 * Math.sin(2.2 * x1);
export const TIDE_SHARPNESS = 4;

export function tidalFlat(seed: number, n: number): LabeledPoint[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const x1 = Number((rng.next() * 3 - 1.5).toFixed(2));
		const x2 = Number((rng.next() * 2 - 0.5).toFixed(2));
		const pDry = 1 / (1 + Math.exp(-TIDE_SHARPNESS * (x2 - tideLine(x1))));
		return { x1, x2, label: rng.next() < pDry ? 0 : 1 };
	});
}

/** 60 spots to train on and 200 to validate on. */
export const tidalTrain = tidalFlat(11, 60);
export const tidalVal = tidalFlat(111, 200);

export const TIDAL_BOUNDS: [[number, number], [number, number]] = [
	[-1.5, 1.5],
	[-0.5, 1.5]
];
