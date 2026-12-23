import { describe, expect, it } from 'vitest';
import { fitOls, gradientDescent, linearRegression, mse, r2 } from './linreg.ts';
import { expectClose, fx } from './testing.ts';

describe('linear regression vs. scikit-learn', () => {
	fx.linreg.forEach((c, k) => {
		it(`OLS matches LinearRegression (case ${k})`, () => {
			const line = fitOls(c.x, c.y);
			expectClose(line.slope, c.slope, 1e-9, 1e-12);
			expectClose(line.intercept, c.intercept, 1e-9, 1e-10);
			expectClose(mse(line, c.x, c.y), c.mse, 1e-9);
			expectClose(r2(line, c.x, c.y), c.r2, 1e-9, 1e-12);
		});
		it(`a manual line is scored like sklearn's metrics (case ${k})`, () => {
			expectClose(mse(c.manual, c.x, c.y), c.manualMse, 1e-9);
			expectClose(r2(c.manual, c.x, c.y), c.manualR2, 1e-9);
		});
		it(`gradient descent converges to the OLS line (case ${k})`, () => {
			const path = gradientDescent(c.x, c.y, { slope: 0, intercept: 0 }, { steps: 200 });
			const last = path[path.length - 1];
			expectClose(last.slope, c.slope, 1e-6, 1e-8);
			expectClose(last.intercept, c.intercept, 1e-6, 1e-6);
		});
	});

	it('gradient descent never increases the MSE', () => {
		const c = fx.linreg[0];
		const losses = gradientDescent(c.x, c.y, c.manual, { steps: 40 }).map((l) => mse(l, c.x, c.y));
		for (let i = 1; i < losses.length; i++) expect(losses[i]).toBeLessThanOrEqual(losses[i - 1]);
	});

	it('the path starts at the given line', () => {
		const c = fx.linreg[1];
		const [first] = gradientDescent(c.x, c.y, c.manual, { steps: 1 });
		expectClose(first.slope, c.manual.slope, 1e-12);
		expectClose(first.intercept, c.manual.intercept, 1e-12);
	});

	it('refuses data without spread in x', () => {
		expect(() => fitOls([2, 2, 2], [1, 2, 3])).toThrow();
	});

	it('the ModelSpec wrapper scores and fits like the plain functions', () => {
		const c = fx.linreg[0];
		const d = { x: c.x, y: c.y };
		expectClose(linearRegression.loss(c.manual, d), c.manualMse, 1e-9);
		expectClose(linearRegression.fit(d).slope, c.slope, 1e-9);
		expect(linearRegression.path(d, c.manual, { steps: 3 })).toHaveLength(4);
	});
});
