import { describe, expect, it } from 'vitest';
import { DELIVERY_TIME_DOMAIN, DELIVERY_TRAIN, deliveries } from './deliveries.ts';
import { bestConstant, constantMse, r2Of } from '#lib/ml/baseline.ts';

describe('deliveries', () => {
	const rows = deliveries();
	const train = rows.slice(0, DELIVERY_TRAIN).map((d) => d.time);
	const test = rows.slice(DELIVERY_TRAIN).map((d) => d.time);

	it('is deterministic, rounded and inside the domain', () => {
		expect(deliveries()).toEqual(rows);
		expect(rows).toHaveLength(40);
		rows.forEach((d) => {
			expect(Number.isInteger(d.time)).toBe(true);
			expect(d.time).toBeLessThanOrEqual(DELIVERY_TIME_DOMAIN[1]);
			expect(Math.round(d.distance * 10) / 10).toBe(d.distance);
		});
	});

	it('tells the story: a skewed target, and a training mean that misses the test rows', () => {
		expect(bestConstant(train, 'mse')).toBeCloseTo(36.8, 10);
		expect(bestConstant(train, 'mae')).toBe(31);
		const mean = new Array(test.length).fill(36.8);
		expect(r2Of(test, mean)).toBeCloseTo(-0.501, 3);
		// on the test rows the training median beats the training mean even on the MSE
		expect(constantMse(31, test)).toBeLessThan(constantMse(36.8, test));
	});
});
