import { describe, expect, it } from 'vitest';
import { apartmentsWithExtras } from './apartments.ts';
import { fitConstrained, fitLinear, standardize } from '#lib/ml/linear.ts';

describe('apartmentsWithExtras', () => {
	const rows = apartmentsWithExtras();
	const { Z } = standardize(rows.map((d) => [d.size, d.distance, d.rooms, d.floor, d.house]));
	const ys = rows.map((d) => d.rent);

	it('is deterministic and rounded', () => {
		expect(apartmentsWithExtras()).toEqual(rows);
		expect(rows).toHaveLength(40);
		rows.forEach((d) => {
			expect(Number.isInteger(d.size) && Number.isInteger(d.rent)).toBe(true);
			expect(d.rooms).toBeGreaterThanOrEqual(1);
			expect(d.rooms).toBeLessThanOrEqual(5);
			expect(d.house).toBeGreaterThanOrEqual(1);
		});
	});

	it('lasso drops house number, floor, distance and rooms in that order as the budget shrinks', () => {
		const active = (b: number) =>
			fitConstrained(Z, ys, 'lasso', b).model.weights.map((w) => Math.abs(w) > 1e-6);
		expect(fitLinear(Z, ys).weights.every((w) => Math.abs(w) > 1)).toBe(true);
		expect(active(440)).toEqual([true, true, true, true, false]);
		expect(active(250)).toEqual([true, true, true, false, false]);
		expect(active(150)).toEqual([true, false, true, false, false]);
		expect(active(80)).toEqual([true, false, false, false, false]);
	});

	it('ridge keeps every weight', () => {
		const w = fitConstrained(Z, ys, 'ridge', 100).model.weights;
		expect(w.every((v) => Math.abs(v) > 1e-3)).toBe(true);
	});
});
