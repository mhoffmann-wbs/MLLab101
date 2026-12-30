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
import { PURPLE, SWATCHES, startLayout } from './setup.ts';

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
});
