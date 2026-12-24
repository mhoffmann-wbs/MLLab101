import { describe, expect, it } from 'vitest';
import { CRESCENT_BOUNDS, crescentsTest, crescentsTrain } from './crescents.ts';
import { inspections } from './inspections.ts';
import {
	CHARGE_TIME_DOMAIN,
	fastChargeSample,
	fastChargeTruth,
	fuelConsumption,
	fuelSample,
	SPEED_DOMAIN
} from './synthetic.ts';
import { averagePrecision, bestThreshold, f1, misclassificationCost } from '#lib/ml/evaluation.ts';

describe('evaluation datasets', () => {
	it('inspections: 80 good and 20 defective parts with scores in (0, 1)', () => {
		const d = inspections();
		expect(d.filter((p) => p.label === 0)).toHaveLength(80);
		expect(d.filter((p) => p.label === 1)).toHaveLength(20);
		for (const p of d) {
			expect(p.score).toBeGreaterThan(0);
			expect(p.score).toBeLessThan(1);
		}
	});

	it('inspections, numbers quoted in the threshold text: cost goal and AP', () => {
		const d = inspections();
		const y = d.map((p) => p.label);
		const s = d.map((p) => p.score);
		const cost = (k: number) => (c: Parameters<typeof f1>[0]) =>
			-misclassificationCost(c, { fp: 1, fn: k });
		const b10 = bestThreshold(y, s, cost(10));
		expect([b10.threshold, -b10.value, b10.fp, b10.fn]).toEqual([0.5, 15, 5, 1]);
		const b1 = bestThreshold(y, s, cost(1));
		expect([b1.threshold, -b1.value]).toEqual([0.57, 5]);
		const b20 = bestThreshold(y, s, cost(20));
		expect([b20.threshold, b20.fn, b20.fp]).toEqual([0.41, 0, 15]);
		const bf = bestThreshold(y, s, f1);
		expect(bf.threshold).toBe(0.57);
		expect(misclassificationCost(bf, { fn: 10 })).toBe(32);
		expect(averagePrecision(y, s)).toBeCloseTo(0.92, 2);
	});
	it('crescents: 80 training and 100 test points inside the plot range', () => {
		expect(crescentsTrain).toHaveLength(80);
		expect(crescentsTest).toHaveLength(100);
		for (const p of [...crescentsTrain, ...crescentsTest]) {
			expect(p.x1).toBeGreaterThanOrEqual(CRESCENT_BOUNDS[0][0]);
			expect(p.x1).toBeLessThanOrEqual(CRESCENT_BOUNDS[0][1]);
			expect(p.x2).toBeGreaterThanOrEqual(CRESCENT_BOUNDS[1][0]);
			expect(p.x2).toBeLessThanOrEqual(CRESCENT_BOUNDS[1][1]);
		}
	});

	it('fuel samples come from the same generator as the fuel dataset', () => {
		const a = fuelSample(5, 30);
		expect(a).toEqual(
			fuelConsumption(5, 30).map(({ speed, consumption }) => ({ speed, consumption }))
		);
		for (const p of fuelSample(99, 15)) {
			expect(p.speed).toBeGreaterThanOrEqual(SPEED_DOMAIN[0]);
			expect(p.speed).toBeLessThanOrEqual(SPEED_DOMAIN[1]);
		}
	});

	it('fast-charge samples follow a curve with a corner at 40 minutes', () => {
		expect(fastChargeTruth(0)).toBe(5);
		expect(fastChargeTruth(40)).toBeCloseTo(80, 12);
		expect(fastChargeTruth(40 + 1e-9)).toBeCloseTo(80, 6);
		expect(fastChargeTruth(120)).toBeLessThan(100);
		const a = fastChargeSample(3);
		expect(a).toEqual(fastChargeSample(3));
		expect(a).toHaveLength(15);
		for (const p of a) {
			expect(Number.isInteger(p.minutes)).toBe(true);
			expect(p.minutes).toBeGreaterThanOrEqual(CHARGE_TIME_DOMAIN[0]);
			expect(p.minutes).toBeLessThanOrEqual(CHARGE_TIME_DOMAIN[1]);
			expect(p.charge).toBe(Number(p.charge.toFixed(1)));
		}
	});
});
