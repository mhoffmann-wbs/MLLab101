import type { Digit } from '#lib/data/digits.ts';
import { createRng } from '#lib/ml/rng.ts';

/**
 * The 24 digits you arrange by hand, as indices into the bundled 600: for each of 0, 1 and 7 the
 * first eight whose ten nearest neighbours (in pixels, among all 600) all show the same digit, except
 * that the last seven is #309, a seven whose nearest neighbours are all ones.
 */
export const HAND_CLASSES = [0, 1, 7] as const;
export const HAND_INDICES = [
	50, 53, 94, 127, 139, 151, 153, 174, 21, 27, 40, 42, 44, 61, 63, 64, 24, 155, 166, 176, 185, 212,
	220, 309
];
/** Position of seven #309 in the hand set. */
export const ODD_SEVEN = 23;

export function handDigits(all: readonly Digit[]): Digit[] {
	return HAND_INDICES.map((i) => all[i]);
}

/** Half-widths of the map offered by the size slider. */
export const SIZES = [1, 1.5, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200];

export function nearestSizeIndex(s: number): number {
	let best = 0;
	SIZES.forEach((v, i) => {
		if (Math.abs(Math.log(v / s)) < Math.abs(Math.log(SIZES[best] / s))) best = i;
	});
	return best;
}

/**
 * Where the digits start in the You mode, as fractions of the map's half-width: a shuffled 6 × 4
 * grid with a little jitter, so no thumbnail hides another and no group is pre-formed.
 */
export function startLayout(n: number, seed = 4): [number, number][] {
	const rng = createRng(seed);
	const cols = 6;
	const rows = Math.ceil(n / cols);
	const slots = Array.from({ length: cols * rows }, (_, k) => k);
	for (let i = slots.length - 1; i > 0; i--) {
		const j = Math.floor(rng.next() * (i + 1));
		[slots[i], slots[j]] = [slots[j], slots[i]];
	}
	const r3 = (v: number) => Math.round(v * 1000) / 1000;
	return Array.from({ length: n }, (_, i) => {
		const k = slots[i];
		const x = -0.8 + (1.6 * (k % cols)) / (cols - 1) + (rng.next() - 0.5) * 0.12;
		const y = 0.75 - (1.5 * Math.floor(k / cols)) / (rows - 1) + (rng.next() - 0.5) * 0.12;
		return [r3(x), r3(y)];
	});
}

/** Round to 2 decimals, as the Python snippet lists the map. */
export const round2 = (v: number) => Math.round(v * 100) / 100;
