import { describe, expect, it } from 'vitest';
import { binValues } from './bins.ts';

describe('binValues', () => {
	it('counts values into explicit edges within a domain', () => {
		const bins = binValues([0.5, 1.5, 1.6, 2.5, 2.9], [1, 2], [0, 3]);
		expect(bins.map((b) => [b.x0, b.x1, b.count])).toEqual([
			[0, 1, 1],
			[1, 2, 2],
			[2, 3, 2]
		]);
	});

	it('keeps every value when asking for a bin count', () => {
		const values = Array.from({ length: 100 }, (_, i) => i / 10);
		const bins = binValues(values, 5);
		expect(bins.reduce((s, b) => s + b.count, 0)).toBe(100);
		expect(bins[0].x0).toBeLessThanOrEqual(0);
	});
});
