import type { Digit } from '#lib/data/digits.ts';
import { createRng } from '#lib/ml/rng.ts';

export type Example = 'colours' | 'digits';

export type Family = 'red' | 'yellow' | 'green' | 'blue' | 'purple';
export interface Swatch {
	/** Red, green, blue, 0–255: the swatch's three coordinates. */
	rgb: [number, number, number];
	family: Family;
}

/**
 * The first example: 24 colours as points in 3-D (R, G, B). Four families of one hue each, from
 * darker to lighter with a little jitter in hue and saturation (HSL lightness 0.38–0.66), plus one
 * purple that belongs to none of them; its nearest colours in RGB are the reds.
 */
export const SWATCHES: Swatch[] = [
	{ rgb: [169, 24, 32], family: 'red' },
	{ rgb: [202, 37, 20], family: 'red' },
	{ rgb: [224, 27, 36], family: 'red' },
	{ rgb: [224, 60, 55], family: 'red' },
	{ rgb: [227, 93, 81], family: 'red' },
	{ rgb: [238, 100, 99], family: 'red' },
	{ rgb: [176, 142, 18], family: 'yellow' },
	{ rgb: [210, 180, 12], family: 'yellow' },
	{ rgb: [230, 179, 21], family: 'yellow' },
	{ rgb: [227, 199, 52], family: 'yellow' },
	{ rgb: [244, 190, 64], family: 'yellow' },
	{ rgb: [234, 203, 102], family: 'yellow' },
	{ rgb: [18, 176, 57], family: 'green' },
	{ rgb: [16, 206, 47], family: 'green' },
	{ rgb: [20, 231, 35], family: 'green' },
	{ rgb: [57, 223, 80], family: 'green' },
	{ rgb: [65, 244, 100], family: 'green' },
	{ rgb: [97, 240, 112], family: 'green' },
	{ rgb: [15, 98, 179], family: 'blue' },
	{ rgb: [29, 101, 200], family: 'blue' },
	{ rgb: [31, 112, 234], family: 'blue' },
	{ rgb: [60, 138, 241], family: 'blue' },
	{ rgb: [94, 165, 242], family: 'blue' },
	{ rgb: [203, 36, 219], family: 'purple' }
];
/** Position of the purple in the swatch set. */
export const PURPLE = 23;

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
