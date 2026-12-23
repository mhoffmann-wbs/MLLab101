import { describe, expect, it } from 'vitest';
import { birds, newBirds } from './birds.ts';
import { pointsToXY } from '#lib/ml/metrics.ts';
import { knnLeaveOneOut } from '#lib/ml/knn.ts';

describe('birds', () => {
	it('has 18 per class and 9 new birds, three per class', () => {
		const d = birds();
		expect(d).toHaveLength(54);
		const t = newBirds();
		expect(t).toHaveLength(9);
		for (const c of [0, 1, 2]) expect(t.filter((p) => p.label === c)).toHaveLength(3);
		for (const p of d) expect(Number.isFinite(p.x1 + p.x2)).toBe(true);
	});
	it('overlaps: k = 1 is clearly worse than a moderate k, and nothing is perfect', () => {
		const { X, y } = pointsToXY(birds());
		const one = knnLeaveOneOut(X, y, 1, 3);
		const five = knnLeaveOneOut(X, y, 5, 3);
		expect(five).toBeGreaterThan(one + 0.05);
		expect(five).toBeLessThan(0.95);
	});
});
