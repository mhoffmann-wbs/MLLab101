import type { Digit } from '#lib/data/digits.ts';
import { createRng } from '#lib/ml/rng.ts';

/** The digits you arrange by hand: the first 8 ones, fours and eights in the bundled 600. */
export const HAND_CLASSES = [1, 4, 8] as const;
export const PER_CLASS = 8;

export function handDigits(all: readonly Digit[]): Digit[] {
	return HAND_CLASSES.flatMap((c) => all.filter((d) => d.label === c).slice(0, PER_CLASS));
}

/** Choices offered for n_neighbors (itself included, as in umap-learn) and min_dist. */
export const NEIGHBOURS = { min: 3, max: 10, start: 5 };
export const MIN_DISTS = [0, 0.1, 0.25, 0.5];

/** The map you draw on spans 0–10 on both axes, like every UMAP start. */
export const SPAN = 10;

/**
 * Where the digits start in the You mode: a shuffled 6 × 4 grid with a little jitter, so no
 * thumbnail hides another and no group is pre-formed.
 */
export function startLayout(n: number, seed = 7): [number, number][] {
	const rng = createRng(seed);
	const cols = 6;
	const rows = Math.ceil(n / cols);
	const slots = Array.from({ length: cols * rows }, (_, k) => k);
	for (let i = slots.length - 1; i > 0; i--) {
		const j = Math.floor(rng.next() * (i + 1));
		[slots[i], slots[j]] = [slots[j], slots[i]];
	}
	return Array.from({ length: n }, (_, i) => {
		const k = slots[i];
		const x = 1 + (8 * (k % cols)) / (cols - 1) + (rng.next() - 0.5) * 0.6;
		const y = 9 - (8 * Math.floor(k / cols)) / (rows - 1) + (rng.next() - 0.5) * 0.6;
		return [round2(x), round2(y)];
	});
}

/** Round to 2 decimals, as the Python snippet lists the map. */
export const round2 = (v: number) => Math.round(v * 100) / 100;
