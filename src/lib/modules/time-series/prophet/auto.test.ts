import { describe, expect, it } from 'vitest';
import { active, allKs, CANDIDATES, gridRow, TRAIN_N } from './auto.ts';

describe('automatic changepoints on the zoo series', () => {
	const rows = allKs.map(gridRow);
	const at = (k: number) => rows.find((r) => r.k === k)!;
	const days = (k: number) => active(at(k).params).map((a) => a.day);

	it('Prophet candidates: 25 days over the first 80 % of the 1006 training days', () => {
		expect(TRAIN_N).toBe(1006);
		expect(CANDIDATES).toHaveLength(25);
		expect(CANDIDATES.at(-1)).toBe(803);
	});

	it("Prophet's default τ = 0.05 keeps the changepoints next to the true bends (day 400, day 800)", () => {
		expect(at(0).tau).toBeCloseTo(0.05, 12);
		expect(days(0)).toEqual([385, 771, 803]);
		const d = active(at(0).params);
		expect(d[0].delta).toBeCloseTo(20.3, 1); // true: 0.06/day = 21.9/year
		expect(d[1].delta + d[2].delta).toBeCloseTo(-25.1, 1); // true: −29.2/year
	});

	it('trend error is U-shaped in τ; a tight τ also ruins the forecast', () => {
		const best = rows.reduce((b, r) => (r.trendError < b.trendError ? r : b));
		expect(best.k).toBe(7);
		expect(best.trendError).toBeCloseTo(0.418, 3);
		expect(at(20).trendError).toBeGreaterThan(1);
		expect(at(20).active).toBe(10);
		expect(at(-34).trendError).toBeGreaterThan(3);
		expect(at(-34).active).toBe(1);
		expect(at(0).testMse).toBeLessThan(19.5);
		expect(at(-34).testMse).toBeGreaterThan(60);
	});
});
