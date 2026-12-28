import { correlate2d, type Grid } from '#lib/ml/conv.ts';
import type { Digit } from '#lib/data/digits.ts';

/**
 * The digits on offer, by index in the bundled set: a 1, 7, 4, 0, 3 and 8. The 1 (index 106) is picked for an
 * upright stroke, so the vertical-edge kernel has a clean edge to find; the others are the first of their label.
 */
export const DIGIT_INDICES = [106, 6, 3, 10, 2, 0];

export function pickDigits(all: Digit[]): Digit[] {
	return DIGIT_INDICES.map((i) => all[i]);
}

export const roundK = (v: number) => Math.round(v * 1e4) / 1e4;

export interface Preset {
	id: string;
	kernel: Grid;
}
export const PRESETS: Preset[] = [
	{
		id: 'identity',
		kernel: [
			[0, 0, 0],
			[0, 1, 0],
			[0, 0, 0]
		]
	},
	{
		id: 'blur',
		kernel: [
			[0.11, 0.11, 0.11],
			[0.11, 0.11, 0.11],
			[0.11, 0.11, 0.11]
		]
	},
	{
		id: 'sharpen',
		kernel: [
			[0, -1, 0],
			[-1, 5, -1],
			[0, -1, 0]
		]
	},
	{
		id: 'sobelX',
		kernel: [
			[-1, 0, 1],
			[-2, 0, 2],
			[-1, 0, 1]
		]
	},
	{
		id: 'sobelY',
		kernel: [
			[-1, -2, -1],
			[0, 0, 0],
			[1, 2, 1]
		]
	},
	{
		id: 'outline',
		kernel: [
			[-1, -1, -1],
			[-1, 8, -1],
			[-1, -1, -1]
		]
	}
];

/** The hidden kernels of the "find the kernel" task. */
export const MYSTERIES: { id: 'A' | 'B' | 'C'; kernel: Grid }[] = [
	{
		id: 'A',
		kernel: [
			[-1, 0, 1],
			[-1, 0, 1],
			[-1, 0, 1]
		]
	},
	{
		id: 'B',
		kernel: [
			[0, 1, 2],
			[-1, 0, 1],
			[-2, -1, 0]
		]
	},
	{
		id: 'C',
		kernel: [
			[0.5, 1, 0.5],
			[1, 2, 1],
			[0.5, 1, 0.5]
		]
	}
];

export const IDENTITY: Grid = PRESETS[0].kernel;

/** Move the picture `n` pixels to the right; the left fills with zeros, the right edge drops off. */
export function shiftRight(g: Grid, n: number): Grid {
	if (n <= 0) return g;
	return g.map((row) => [...new Array<number>(n).fill(0), ...row.slice(0, row.length - n)]);
}

/** Mean absolute difference between two maps relative to the mean absolute value of the first. */
export function relChange(a: Grid, b: Grid): number {
	let d = 0;
	let s = 0;
	let n = 0;
	a.forEach((row, r) =>
		row.forEach((v, c) => {
			d += Math.abs(v - b[r][c]);
			s += Math.abs(v);
			n++;
		})
	);
	return n && s > 0 ? d / s : 0;
}

const SUP: Record<string, string> = {
	'-': '⁻',
	'0': '⁰',
	'1': '¹',
	'2': '²',
	'3': '³',
	'4': '⁴',
	'5': '⁵',
	'6': '⁶',
	'7': '⁷',
	'8': '⁸',
	'9': '⁹'
};
/** A power of ten as a tick label: 0.001 → 10⁻³. */
export const tenPow = (v: number) =>
	'10' + [...String(Math.round(Math.log10(v)))].map((ch) => SUP[ch] ?? ch).join('');

/** Log-scale domain and decade ticks for a loss curve (zeros are clamped to the bottom). */
export function logDomain(values: readonly number[]) {
	const lo =
		10 ** Math.floor(Math.log10(Math.max(1e-9, Math.min(...values.filter((v) => v > 0), 1))));
	const hi = 10 ** Math.ceil(Math.log10(Math.max(...values, 1e-9) * 1.01));
	const ticks: number[] = [];
	for (let v = lo; v <= hi * 1.0001; v *= 10) ticks.push(v);
	return { lo, hi, ticks };
}

/** The target of the two-kernel example: the strength of vertical edges, whichever way they go. */
export const SOBEL_X: Grid = PRESETS[3].kernel;
export const absEdgeTarget = (img: Grid): Grid =>
	correlate2d(img, SOBEL_X, 'valid').map((row) => row.map(Math.abs));

/** The two-kernel example starts from the vertical edge and the identity. */
export const TWO_START: Grid[] = [SOBEL_X, IDENTITY];
