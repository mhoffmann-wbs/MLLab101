import { describe, expect, it } from 'vitest';
import { createRng } from '#lib/ml/rng.ts';
import {
	affinities,
	flatMap,
	klDivergence,
	randomStart,
	tsnePath,
	unflatMap
} from '#lib/ml/tsne.ts';
import { hueName, PURPLE, startLayout, swatchColours, SWATCHES } from './setup.ts';

const X = SWATCHES.map((s) => s.rgb);
const dist = (a: number[], b: number[]) => Math.hypot(...a.map((v, k) => v - b[k]));
const nearest = (P: number[][], i: number, k: number) =>
	P.map((p, j) => ({ j, d: dist(P[i], p) }))
		.filter((e) => e.j !== i)
		.sort((a, b) => a.d - b.d)
		.slice(0, k)
		.map((e) => e.j);

describe('t-SNE colour swatches', () => {
	it('has 24 swatches in four families of one hue plus the purple', () => {
		expect(SWATCHES).toHaveLength(24);
		expect(SWATCHES[PURPLE].family).toBe('purple');
		expect(SWATCHES.filter((s) => s.family === 'purple')).toHaveLength(1);
	});

	it("puts every family colour's two nearest colours in its own family", () => {
		SWATCHES.forEach((s, i) => {
			if (i === PURPLE) return;
			for (const j of nearest(X, i, 2)) expect(SWATCHES[j].family).toBe(s.family);
		});
	});

	it('makes the reds the purple’s three nearest colours, all far away', () => {
		for (const j of nearest(X, PURPLE, 3)) expect(SWATCHES[j].family).toBe('red');
		const own = SWATCHES.map((_, i) => (i === PURPLE ? 0 : dist(X[i], X[nearest(X, i, 1)[0]])));
		expect(dist(X[PURPLE], X[nearest(X, PURPLE, 1)[0]])).toBeGreaterThan(2 * Math.max(...own));
	});

	it('t-SNE at perplexity 5 separates the families and beats the start layout', () => {
		const aff = affinities(X, 5);
		const runs = [1, 2, 3, 4, 5].map((seed) => {
			const rng = createRng(seed);
			return tsnePath(
				aff,
				randomStart(24, () => rng.normal()),
				{ every: 1000 }
			).at(-1)!;
		});
		const best = runs.reduce((a, b) => (b.kl < a.kl ? b : a));
		const Y = unflatMap(best.Y);
		SWATCHES.forEach((s, i) => {
			if (i === PURPLE) return;
			expect(SWATCHES[nearest(Y, i, 1)[0]].family).toBe(s.family);
		});
		const start = klDivergence(aff, flatMap(startLayout(24).map(([x, y]) => [x * 20, y * 20])));
		expect(best.kl).toBeLessThan(0.1);
		expect(start).toBeGreaterThan(5 * best.kl);
	});

	it('names every family colour after its family', () => {
		SWATCHES.forEach((s) => expect(hueName(s.rgb)).toBe(s.family));
	});

	it('moves the colours like colorsys (Python) between the circle and the groups', () => {
		// colorsys.hls_to_rgb of the same interpolation, rounded; listed by gen in Python
		const ref: Record<string, number[][]> = {
			'0': [
				[230, 25, 128],
				[230, 25, 76],
				[230, 25, 25],
				[230, 76, 25],
				[230, 128, 25],
				[230, 179, 25],
				[229, 230, 25],
				[179, 230, 25],
				[128, 230, 25],
				[76, 230, 25],
				[25, 230, 25],
				[25, 230, 77],
				[25, 230, 128],
				[25, 230, 179],
				[25, 229, 230],
				[25, 179, 230],
				[25, 127, 230],
				[25, 76, 230],
				[25, 25, 230],
				[77, 25, 230],
				[127, 25, 230],
				[179, 25, 230],
				[230, 25, 229],
				[230, 25, 178]
			],
			'0.3': [
				[211, 25, 93],
				[221, 24, 53],
				[228, 26, 29],
				[228, 70, 35],
				[228, 112, 43],
				[232, 145, 48],
				[214, 201, 23],
				[198, 224, 21],
				[173, 230, 24],
				[136, 229, 34],
				[114, 234, 37],
				[84, 230, 49],
				[23, 214, 104],
				[22, 223, 137],
				[24, 230, 173],
				[35, 227, 211],
				[37, 213, 234],
				[47, 185, 233],
				[22, 51, 215],
				[36, 27, 221],
				[74, 27, 231],
				[114, 36, 233],
				[150, 46, 234],
				[226, 29, 197]
			],
			'0.7': [
				[187, 25, 55],
				[210, 22, 23],
				[226, 27, 33],
				[225, 63, 46],
				[227, 99, 65],
				[235, 113, 77],
				[192, 166, 20],
				[216, 210, 16],
				[230, 226, 22],
				[207, 228, 44],
				[223, 240, 52],
				[200, 232, 79],
				[20, 192, 76],
				[19, 213, 85],
				[22, 231, 95],
				[48, 225, 131],
				[53, 240, 163],
				[75, 237, 172],
				[18, 80, 194],
				[28, 68, 209],
				[29, 56, 233],
				[49, 64, 238],
				[73, 79, 239],
				[222, 33, 220]
			]
		};
		for (const [a, rows] of Object.entries(ref)) {
			swatchColours(Number(a)).forEach((c, i) =>
				c.forEach((v, k) => expect(Math.abs(v - rows[i][k])).toBeLessThanOrEqual(1))
			);
		}
		expect(swatchColours(1)).toEqual(SWATCHES.map((s) => s.rgb));
	});

	it('spaces the circle evenly: every swatch the same distance from its two hue neighbours', () => {
		const C = swatchColours(0);
		const steps = C.map((c, i) => dist(c, C[(i + 1) % 24]));
		for (const d of steps) expect(Math.abs(d - steps[0])).toBeLessThan(2);
		C.forEach((_, i) =>
			expect(new Set(nearest(C, i, 2))).toEqual(new Set([(i + 23) % 24, (i + 1) % 24]))
		);
	});

	it('closes the circle into a ring at perplexity 2 in the best of 5 runs', () => {
		const aff = affinities(swatchColours(0), 2);
		const runs = [1, 2, 3, 4, 5].map((seed) => {
			const rng = createRng(seed);
			return tsnePath(
				aff,
				randomStart(24, () => rng.normal()),
				{ every: 1000 }
			).at(-1)!;
		});
		const best = runs.reduce((a, b) => (b.kl < a.kl ? b : a));
		const Y = unflatMap(best.Y);
		Y.forEach((_, i) =>
			expect(new Set(nearest(Y, i, 2))).toEqual(new Set([(i + 23) % 24, (i + 1) % 24]))
		);
		console.log('ring KL', runs.map((r) => r.kl.toFixed(3)).join(' '));
	});
});
