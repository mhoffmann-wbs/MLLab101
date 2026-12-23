import { describe, expect, it } from 'vitest';
import { seedsTest, seedsTrain, SEED_BOUNDS } from './seeds.ts';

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
