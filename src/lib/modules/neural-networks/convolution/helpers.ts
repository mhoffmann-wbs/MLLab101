import type { Grid } from '#lib/ml/conv.ts';
import type { Digit } from '#lib/data/digits.ts';

/** The digits on offer: the first image of each of these labels in the bundled set. */
export const DIGIT_LABELS = [1, 7, 4, 0, 3, 8];

export function pickDigits(all: Digit[]): Digit[] {
	return DIGIT_LABELS.map((l) => all.find((d) => d.label === l)!);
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
