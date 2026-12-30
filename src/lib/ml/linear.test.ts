import { describe, expect, it } from 'vitest';
import {
	fitConstrained,
	fitLasso,
	fitLinear,
	fitRidge,
	gradientDescentLinear,
	l1,
	l2,
	lassoObjective,
	mseLinear,
	multipleRegression,
	penaltyPath,
	r2Linear,
	ridgeObjective,
	standardize
} from './linear.ts';
import { lstsq, solve } from './linalg.ts';
import { fitPoly, msePoly, polyFeatures, predictPoly } from './poly.ts';
import { expectClose, fx } from './testing.ts';

const closeAll = (a: number[], b: number[], rel: number, abs: number) =>
	a.forEach((v, i) => expectClose(v, b[i], rel, abs));

describe('linear algebra', () => {
	it('solve and lstsq agree on a square system', () => {
		const A = [
			[4, 1, 2],
			[1, 3, 0],
			[2, 0, 5]
		];
		const b = [1, 2, 3];
		closeAll(lstsq(A, b), solve(A, b), 1e-12, 1e-14);
	});
	it('lstsq refuses dependent columns', () => {
		expect(() =>
			lstsq(
				[
					[1, 2],
					[2, 4],
					[3, 6]
				],
				[1, 2, 3]
			)
		).toThrow();
	});
});

describe('multiple regression vs. scikit-learn', () => {
	fx.multi.forEach((c, k) => {
		it(`OLS matches LinearRegression (case ${k})`, () => {
			const m = fitLinear(c.X, c.y);
			closeAll(m.weights, c.weights, 1e-9, 1e-10);
			expectClose(m.intercept, c.intercept, 1e-9, 1e-9);
			expectClose(mseLinear(m, c.X, c.y), c.mse, 1e-9);
			expectClose(r2Linear(m, c.X, c.y), c.r2, 1e-9);
		});
		it(`manual weights are scored like sklearn's metrics (case ${k})`, () => {
			expectClose(mseLinear(c.manual, c.X, c.y), c.manualMse, 1e-9);
			expectClose(r2Linear(c.manual, c.X, c.y), c.manualR2, 1e-9);
		});
		it(`gradient descent converges to OLS and never increases the MSE (case ${k})`, () => {
			const start = { weights: c.weights.map(() => 0), intercept: 0 };
			const path = gradientDescentLinear(c.X, c.y, start, { steps: 2000 });
			const last = path[path.length - 1];
			closeAll(last.weights, c.weights, 1e-6, 1e-8);
			expectClose(last.intercept, c.intercept, 1e-6, 1e-6);
			const losses = path.map((m) => mseLinear(m, c.X, c.y));
			for (let i = 1; i < losses.length; i++)
				expect(losses[i]).toBeLessThanOrEqual(losses[i - 1] * (1 + 1e-12));
		});
	});

	it('the ModelSpec wrapper', () => {
		const c = fx.multi[0];
		const d = { X: c.X, y: c.y };
		expectClose(multipleRegression.loss(c.manual, d), c.manualMse, 1e-9);
		closeAll(multipleRegression.fit(d).weights, c.weights, 1e-9, 1e-10);
		const path = multipleRegression.path(d, c.manual, { steps: 3 });
		expect(path).toHaveLength(4);
		closeAll(path[0].weights, c.manual.weights, 1e-12, 1e-12);
	});
});

describe('polynomial regression vs. scikit-learn', () => {
	const p = fx.poly;
	p.fits.forEach((f) => {
		it(`degree ${f.degree} matches PolynomialFeatures + LinearRegression`, () => {
			const m = fitPoly(p.u, p.y, f.degree);
			// High degrees are ill-conditioned, so allow a little more slack there
			const rel = f.degree > 6 ? 1e-5 : 1e-9;
			closeAll(m.weights, f.weights, rel, rel);
			expectClose(m.intercept, f.intercept, rel, rel);
			expectClose(msePoly(m, p.u, p.y), f.trainMse, rel * 10, 1e-12);
			expectClose(msePoly(m, p.uTest, p.yTest), f.testMse, rel * 10, 1e-12);
		});
	});
	it('features and prediction agree', () => {
		expect(polyFeatures([2], 3)).toEqual([[2, 4, 8]]);
		expect(predictPoly({ weights: [1, 2], intercept: 3 }, 2)).toBe(3 + 2 + 8);
	});
	it('degree 0 predicts the mean', () => {
		expect(fitPoly([1, 2, 3], [1, 2, 6], 0)).toEqual({ weights: [], intercept: 3 });
	});
	it('training error never rises with the degree', () => {
		const errs = [0, 1, 2, 3, 4, 5, 6].map((d) => msePoly(fitPoly(p.u, p.y, d), p.u, p.y));
		for (let i = 1; i < errs.length; i++) expect(errs[i]).toBeLessThanOrEqual(errs[i - 1] + 1e-12);
	});
});

describe('ridge and lasso vs. scikit-learn', () => {
	const c = fx.penalized;
	c.ridge.forEach((r) => {
		it(`Ridge(alpha=${r.alpha})`, () => {
			const m = fitRidge(c.X, c.y, r.alpha);
			closeAll(m.weights, r.weights, 1e-9, 1e-9);
			expectClose(m.intercept, r.intercept, 1e-12);
		});
	});
	c.lasso.forEach((r) => {
		it(`Lasso(alpha=${r.alpha})`, () => {
			const m = fitLasso(c.X, c.y, r.alpha);
			closeAll(m.weights, r.weights, 1e-7, 1e-7);
			expectClose(m.intercept, r.intercept, 1e-12);
			r.weights.forEach((w, j) => {
				if (w === 0) expect(m.weights[j]).toBe(0);
			});
		});
	});
	it('warm-started lasso path equals cold fits', () => {
		const alphas = c.lasso.map((r) => r.alpha);
		penaltyPath(c.X, c.y, 'lasso', alphas).forEach((m, k) =>
			closeAll(m.weights, c.lasso[k].weights, 1e-7, 1e-7)
		);
	});
	it('the fitted models minimise their objectives', () => {
		const alpha = 10;
		const r = fitRidge(c.X, c.y, alpha);
		const s = fitLasso(c.X, c.y, alpha);
		for (const d of [-1, 1]) {
			const nudge = (w: number[]) => w.map((v, j) => (j === 0 ? v + d * 0.01 : v));
			const rn = { ...r, weights: nudge(r.weights) };
			const sn = { ...s, weights: nudge(s.weights) };
			expect(ridgeObjective(rn, c.X, c.y, alpha)).toBeGreaterThan(
				ridgeObjective(r, c.X, c.y, alpha)
			);
			expect(lassoObjective(sn, c.X, c.y, alpha)).toBeGreaterThan(
				lassoObjective(s, c.X, c.y, alpha)
			);
		}
	});
	it('ridge with more columns than rows (dual form) solves the normal equations', () => {
		// 6 rows, 10 columns: the gradient Xcᵀ(Xc w − yc) + α w of the centred problem is zero
		const X = Array.from({ length: 6 }, (_, i) =>
			Array.from({ length: 10 }, (_, j) => Math.sin(3 * i + 7 * j + i * j))
		);
		const y = [3, -1, 4, 1, -5, 9];
		const alpha = 0.7;
		const m = fitRidge(X, y, alpha);
		const mx = Array.from({ length: 10 }, (_, j) => X.reduce((a, r) => a + r[j], 0) / 6);
		const my = y.reduce((a, b) => a + b, 0) / 6;
		const res = X.map(
			(r, i) => r.reduce((a, v, j) => a + (v - mx[j]) * m.weights[j], 0) - (y[i] - my)
		);
		m.weights.forEach((w, j) => {
			const g = X.reduce((a, r, i) => a + (r[j] - mx[j]) * res[i], 0) + alpha * w;
			expect(Math.abs(g)).toBeLessThan(1e-10);
		});
		expect(m.intercept).toBeCloseTo(my - mx.reduce((a, v, j) => a + v * m.weights[j], 0), 12);
	});
	it('constrained fits sit on the budget boundary and beat any other point there', () => {
		for (const [penalty, norm] of [
			['ridge', l2],
			['lasso', l1]
		] as const) {
			const budget = 120;
			const { model, alpha } = fitConstrained(c.X, c.y, penalty, budget);
			expect(alpha).toBeGreaterThan(0);
			expectClose(norm(model.weights), budget, 1e-8);
			const best = mseLinear(model, c.X, c.y);
			// Random points on the boundary are never better
			for (let k = 0; k < 50; k++) {
				const dir = [Math.sin(k), Math.cos(k * 1.7), Math.sin(k * 0.3 + 1)];
				const s = budget / norm(dir);
				const w = { weights: dir.map((v) => v * s), intercept: model.intercept };
				expect(mseLinear(w, c.X, c.y)).toBeGreaterThanOrEqual(best - 1e-6);
			}
		}
	});
	it('a generous budget returns the OLS fit', () => {
		const { model, alpha } = fitConstrained(c.X, c.y, 'ridge', 1e6);
		expect(alpha).toBe(0);
		closeAll(model.weights, fitLinear(c.X, c.y).weights, 1e-12, 1e-12);
	});
	it('standardize uses population sd', () => {
		const { Z, mean, sd } = standardize([[1], [3]]);
		expect(mean).toEqual([2]);
		expect(sd).toEqual([1]);
		expect(Z).toEqual([[-1], [1]]);
	});
});
