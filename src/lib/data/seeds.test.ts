import { describe, expect, it } from 'vitest';
import { accuracy, pointsToXY } from '#lib/ml/metrics.ts';
import { growTree, leafCount, treePredict } from '#lib/ml/tree.ts';
import {
	printsTest,
	printsTrain,
	PRINT_BOUNDS,
	seedsTest,
	seedsTrain,
	SEED_BOUNDS
} from './seeds.ts';

describe('seeds', () => {
	it('has 20 per class for training, 30 for testing, all inside the plot range', () => {
		expect(seedsTrain).toHaveLength(60);
		expect(seedsTest).toHaveLength(90);
		for (const p of [...seedsTrain, ...seedsTest]) {
			expect(p.x1).toBeGreaterThanOrEqual(SEED_BOUNDS[0][0]);
			expect(p.x1).toBeLessThanOrEqual(SEED_BOUNDS[0][1]);
			expect(p.x2).toBeGreaterThanOrEqual(SEED_BOUNDS[1][0]);
			expect(p.x2).toBeLessThanOrEqual(SEED_BOUNDS[1][1]);
		}
	});
});

describe('photo prints', () => {
	it('labels portrait as taller than wide, never near-square, inside the plot range', () => {
		expect(printsTrain).toHaveLength(60);
		expect(printsTest).toHaveLength(80);
		for (const p of [...printsTrain, ...printsTest]) {
			expect(p.label).toBe(p.x2 > p.x1 ? 1 : 0);
			expect(Math.abs(p.x2 - p.x1)).toBeGreaterThanOrEqual(0.5);
			for (const f of [0, 1] as const) {
				const v = f === 0 ? p.x1 : p.x2;
				expect(v).toBeGreaterThanOrEqual(PRINT_BOUNDS[f][0]);
				expect(v).toBeLessThanOrEqual(PRINT_BOUNDS[f][1]);
			}
		}
	});

	it('needs a staircase: full CART fits every training print but misses test prints near the diagonal', () => {
		const tr = pointsToXY(printsTrain);
		const te = pointsToXY(printsTest);
		const tree = growTree(tr.X, tr.y);
		const acc = (d: typeof tr) =>
			accuracy(
				d.y,
				d.X.map((r) => treePredict(tree, r))
			);
		expect(leafCount(tree)).toBe(9);
		expect(acc(tr)).toBe(1);
		expect(acc(te)).toBeCloseTo(0.8875, 4);
	});
});
