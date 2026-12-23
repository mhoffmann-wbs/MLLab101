import { describe, expect, it } from 'vitest';
import { CRESCENT_BOUNDS, crescentsTest, crescentsTrain } from './crescents.ts';
import { inspections } from './inspections.ts';
import { fuelConsumption, fuelSample, SPEED_DOMAIN } from './synthetic.ts';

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
});
