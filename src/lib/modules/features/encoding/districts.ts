import { symbol, symbolCircle, symbolDiamond, symbolSquare, symbolTriangle } from 'd3';
import { DISTRICTS, districtFlats, type District } from '#lib/data/features.ts';
import { fitLinear, predictRow, r2Linear, type LinearModel } from '#lib/ml/linear.ts';

/** The district flats shared by the ordinal and one-hot sections, as plain columns. */
export const data = districtFlats();
export const sizes = data.map((d) => d.size);
export const districts = data.map((d) => d.district as string);
export const rents = data.map((d) => d.rent);

export const SIZE_DOMAIN: [number, number] = [20, 120];
export const RENT_DOMAIN: [number, number] = [550, 1750];

export const names: Record<'en' | 'de', Record<District, string>> = {
	en: { Harbour: 'Harbour', Hillside: 'Hillside', Market: 'Market', Station: 'Station' },
	de: { Harbour: 'Hafen', Hillside: 'Am Hang', Market: 'Markt', Station: 'Bahnhof' }
};

export const colors: Record<District, string> = {
	Harbour: 'var(--series-1)',
	Hillside: 'var(--series-4)',
	Market: 'var(--series-7)',
	Station: 'var(--series-5)'
};
const shapes = {
	Harbour: symbolCircle,
	Hillside: symbolSquare,
	Market: symbolTriangle,
	Station: symbolDiamond
};
export const markerPath = (d: District, size = 64) => symbol(shapes[d], size)() ?? '';

export function rmse(m: LinearModel, X: number[][]) {
	let s = 0;
	for (let i = 0; i < X.length; i++) s += (rents[i] - predictRow(m, X[i])) ** 2;
	return Math.sqrt(s / X.length);
}

const sizeCol = sizes.map((s) => [s]);
export const sizeOnly = fitLinear(sizeCol, rents);
export const sizeOnlyR2 = r2Linear(sizeOnly, sizeCol, rents);

export interface Pt {
	x: number;
	y: number;
}

/** Line of rent against size, clipped to the plot's rent range. */
export function segment(b: number, w: number): Pt[] {
	const [x0, x1] = SIZE_DOMAIN;
	const [lo, hi] = RENT_DOMAIN;
	const at = (x: number) => b + w * x;
	if (Math.abs(w) < 1e-12)
		return b >= lo && b <= hi
			? [
					{ x: x0, y: b },
					{ x: x1, y: b }
				]
			: [];
	const xa = (lo - b) / w;
	const xb = (hi - b) / w;
	const a = Math.max(x0, Math.min(xa, xb));
	const e = Math.min(x1, Math.max(xa, xb));
	return a < e
		? [
				{ x: a, y: at(a) },
				{ x: e, y: at(e) }
			]
		: [];
}

/** Pushes labels apart vertically so that none overlap. */
export function dodge(ys: (number | null)[], gap = 13): (number | null)[] {
	const idx = ys.map((_, i) => i).filter((i) => ys[i] !== null);
	idx.sort((a, b) => (ys[a] as number) - (ys[b] as number));
	const out = [...ys];
	let prev = -Infinity;
	for (const i of idx) {
		out[i] = Math.max(ys[i] as number, prev + gap);
		prev = out[i] as number;
	}
	return out;
}

export { DISTRICTS, type District };
