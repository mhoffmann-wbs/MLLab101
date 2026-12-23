import { describe, expect, it } from 'vitest';
import { contourPaths, logThresholds, sampleGrid } from './grid.ts';

describe('grid sampling', () => {
	it('puts row 0 at the top and samples cell centres', () => {
		const v = sampleGrid((x, y) => x * 10 + y, [0, 2], [0, 2], 2, 2);
		// cells centred at x ∈ {0.5, 1.5}, y ∈ {1.5 (top), 0.5}
		expect(v).toEqual([6.5, 16.5, 5.5, 15.5]);
	});

	it('draws one contour path per threshold', () => {
		const v = sampleGrid((x) => x, [0, 1], [0, 1], 10, 10);
		const paths = contourPaths(v, 10, 10, [0.5], 100, 100);
		expect(paths).toHaveLength(1);
		expect(paths[0]).toMatch(/^M/);
	});

	it('spaces log thresholds geometrically inside the range', () => {
		const t = logThresholds(1, 1000, 2);
		expect(t[0]).toBeCloseTo(10, 9);
		expect(t[1]).toBeCloseTo(100, 9);
	});
});
