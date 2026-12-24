import { describe, expect, it } from 'vitest';
import { cvFolds, gapCurve, HONEST_GAP, N_ROWS, realUse, rows, TEST_SIZE } from './gap.ts';

describe('gap example', () => {
	it('has one row per day from day 13 to day 356', () => {
		expect(N_ROWS).toBe(344);
		expect(rows.origins[0]).toBe(13);
		expect(rows.origins[N_ROWS - 1]).toBe(356);
	});

	it('cross-validation with gap 6 is exactly the weekly refit of real use', () => {
		const folds = cvFolds(8, HONEST_GAP);
		const real = realUse({
			trainStart: 0,
			trainEnd: N_ROWS - 8 * TEST_SIZE - HONEST_GAP,
			testStart: N_ROWS - 8 * TEST_SIZE,
			testEnd: N_ROWS
		});
		expect(real.pred.recent).toEqual(folds.flatMap((f) => f.pred.recent));
		expect(real.pred.linear).toEqual(folds.flatMap((f) => f.pred.linear));
	});

	it('pins the story: without a gap the recent average looks best, with gap 6 the linear model wins', () => {
		const c = gapCurve(8);
		// sklearn on the same series (TimeSeriesSplit(8, test_size=7, gap), LinearRegression):
		// gap 0: 43.8 / 54.2, gap 6: 88.0 / 55.3
		expect(c[0].recent).toBeCloseTo(43.8, 1);
		expect(c[0].linear).toBeCloseTo(54.2, 1);
		expect(c[6].recent).toBeCloseTo(88.0, 1);
		expect(c[6].linear).toBeCloseTo(55.3, 1);
		for (let g = 1; g < c.length; g++) expect(c[g].recent).toBeGreaterThan(c[g - 1].recent);
	});
});
