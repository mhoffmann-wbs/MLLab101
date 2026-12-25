import { describe, expect, it } from 'vitest';
import {
	alignMap,
	mapLoss,
	mapLossGradient,
	mapPath,
	nearest,
	pairsFromBaskets,
	randomMap,
	type Pair,
	type Point2
} from './embedding.ts';
import { createRng } from './rng.ts';
import { expectClose, fx } from './testing.ts';

const c = fx.embeddingMap;
const E = c.E as Point2[];
const pairs = c.pairs as Pair[];

describe('distance embedding', () => {
	it('loss matches a NumPy computation', () => {
		expectClose(mapLoss(E, pairs), c.loss, 1e-12);
	});

	it('gradient matches finite differences', () => {
		const { grad } = mapLossGradient(E, pairs);
		const h = 1e-6;
		E.forEach((_, i) =>
			[0, 1].forEach((k) => {
				const shift = (d: number) =>
					E.map((p, j) => (j === i ? (p.map((v, kk) => (kk === k ? v + d : v)) as Point2) : p));
				const numeric = (mapLoss(shift(h), pairs) - mapLoss(shift(-h), pairs)) / (2 * h);
				expect(Math.abs(grad[i][k] - numeric)).toBeLessThan(1e-8);
			})
		);
	});

	it('is unchanged by rotating and shifting the map, but not by stretching it', () => {
		const t = 0.7;
		const moved = E.map(
			([x, y]) =>
				[x * Math.cos(t) - y * Math.sin(t) + 3, x * Math.sin(t) + y * Math.cos(t) - 1] as Point2
		);
		expectClose(mapLoss(moved, pairs), mapLoss(E, pairs), 1e-12);
		expect(
			mapLoss(
				E.map(([x, y]) => [2 * x, 2 * y] as Point2),
				pairs
			)
		).not.toBeCloseTo(mapLoss(E, pairs), 3);
	});

	it('alignMap matches scipy orthogonal_procrustes', () => {
		alignMap(E, c.target as Point2[]).forEach((p, i) =>
			p.forEach((v, k) => expectClose(v, c.aligned[i][k], 1e-10, 1e-12))
		);
	});

	it('learns a map where categories that go together sit together', () => {
		const baskets = [
			[0, 1, 2],
			[0, 1],
			[1, 2],
			[3, 4, 5],
			[3, 5],
			[4, 5]
		];
		const path = mapPath(
			randomMap(6, createRng(1)),
			pairsFromBaskets(baskets),
			{ kind: 'adam', learningRate: 0.05 },
			300
		);
		const end = path[path.length - 1];
		expect(mapLoss(end, pairsFromBaskets(baskets))).toBeLessThan(
			mapLoss(path[0], pairsFromBaskets(baskets))
		);
		expect(nearest(end, 0).slice(0, 2).sort()).toEqual([1, 2]);
		expect(nearest(end, 3).slice(0, 2).sort()).toEqual([4, 5]);
	});
});
