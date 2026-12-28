import { describe, expect, it } from 'vitest';
import { makeShape, SHAPE_IDS } from './shapes.ts';

describe('playground shapes', () => {
	it('are deterministic, inside the square and rounded', () => {
		for (const id of SHAPE_IDS) {
			const a = makeShape(id, { noise: 20 });
			expect(makeShape(id, { noise: 20 })).toEqual(a);
			for (const [x, y] of a.X) {
				for (const v of [x, y]) {
					expect(v).toBeGreaterThanOrEqual(0.1);
					expect(v).toBeLessThanOrEqual(9.9);
					expect(Number(v.toFixed(2))).toBe(v);
				}
			}
		}
	});

	it('know their parts; noise is −1 and leaves the shape unchanged', () => {
		const clean = makeShape('smiley');
		expect(clean.parts).toBe(4);
		expect(new Set(clean.truth)).toEqual(new Set([0, 1, 2, 3]));
		const noisy = makeShape('smiley', { noise: 10 });
		expect(noisy.X.slice(0, clean.X.length)).toEqual(clean.X);
		expect(noisy.truth!.filter((t) => t === -1).length).toBe(Math.round(clean.X.length * 0.1));
	});

	it('blobs follow count and spread; uniform and custom have no truth', () => {
		expect(makeShape('blobs', { blobCount: 5 }).parts).toBe(5);
		expect(makeShape('blobs', { blobCount: 5 }).X.length).toBe(250);
		expect(makeShape('uniform').truth).toBeNull();
		expect(makeShape('custom', { custom: [[1, 2]] }).X).toEqual([[1, 2]]);
	});
});
