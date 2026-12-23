import { describe, expect, it } from 'vitest';
import { leaves } from './classes.ts';
import { fitLogistic } from '#lib/ml/logistic.ts';
import { accuracy, pointsToXY } from '#lib/ml/metrics.ts';
import { predictLabel } from '#lib/ml/logistic.ts';

describe('leaves', () => {
	const data = leaves();
	it('is seeded, balanced and rounded', () => {
		expect(leaves()).toEqual(data);
		expect(data.filter((p) => p.label === 1)).toHaveLength(28);
		expect(data.length).toBe(56);
		for (const p of data) expect(p.x1).toBe(Number(p.x1.toFixed(2)));
	});
	it('overlaps: finite fit, imperfect accuracy', () => {
		const { X, y } = pointsToXY(data);
		const m = fitLogistic(X, y);
		const w = Math.hypot(...m.weights);
		expect(w).toBeGreaterThan(0.3);
		expect(w).toBeLessThan(6);
		const acc = accuracy(
			y,
			X.map((r) => predictLabel(m, r))
		);
		expect(acc).toBeGreaterThan(0.7);
		expect(acc).toBeLessThan(0.95);
	});
});
