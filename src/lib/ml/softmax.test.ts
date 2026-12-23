import { describe, expect, it } from 'vitest';
import {
	fitSoftmax,
	gradientDescentSoftmax,
	logLossSoftmax,
	predictProbaSoftmax,
	softmaxFromCentres,
	softmaxObjective,
	type SoftmaxModel
} from './softmax.ts';
import { expectClose, fx } from './testing.ts';

const closeAll = (a: number[], b: number[], rel: number, abs: number) =>
	a.forEach((v, i) => expectClose(v, b[i], rel, abs));

describe('softmax regression vs. scikit-learn', () => {
	const c = fx.softmax;
	c.fits.forEach((f) => {
		it(`LogisticRegression(C=${f.C}), three classes`, () => {
			// sklearn's L-BFGS stops about 1e-7 short of the optimum at C = 0.05 (our Newton fit has
			// the lower objective there), hence the absolute tolerance of 1e-7.
			const m = fitSoftmax(c.X, c.y, { C: f.C as number });
			m.weights.forEach((w, k) => closeAll(w, f.weights[k], 1e-6, 1e-7));
			closeAll(m.intercepts, f.intercepts, 1e-6, 1e-7);
			c.X.forEach((r: number[], i: number) =>
				closeAll(predictProbaSoftmax(m, r), f.proba[i], 1e-6, 1e-7)
			);
			expectClose(logLossSoftmax(m, c.X, c.y), f.logLoss, 1e-6);
		});
	});

	it('manual parameters are scored like sklearn log_loss', () => {
		expectClose(logLossSoftmax(c.manual, c.X, c.y), c.manualLogLoss, 1e-12);
	});

	it('the penalised fit minimises the objective', () => {
		const m = fitSoftmax(c.X, c.y, { C: 1 });
		const base = softmaxObjective(m, c.X, c.y, 1);
		for (const d of [-0.01, 0.01]) {
			const w = m.weights.map((r, k) => r.map((v, j) => (k === 1 && j === 0 ? v + d : v)));
			expect(softmaxObjective({ ...m, weights: w }, c.X, c.y, 1)).toBeGreaterThan(base);
		}
	});

	it('gradient descent approaches the fit', () => {
		const start: SoftmaxModel = {
			weights: [
				[0, 0],
				[0, 0],
				[0, 0]
			],
			intercepts: [0, 0, 0]
		};
		const path = gradientDescentSoftmax(c.X, c.y, start, { learningRate: 1, steps: 3000 });
		const losses = path.map((m) => logLossSoftmax(m, c.X, c.y));
		expect(losses[0]).toBeCloseTo(Math.log(3), 12);
		for (let i = 1; i < losses.length; i++)
			expect(losses[i]).toBeLessThanOrEqual(losses[i - 1] + 1e-12);
		expectClose(losses.at(-1)!, c.fits[0].logLoss, 1e-3);
	});
});

describe('nearest-centre parametrisation', () => {
	it('the most probable class is the nearest centre', () => {
		const centres = [
			[1, 1],
			[4, 1],
			[2, 5]
		];
		const m = softmaxFromCentres(centres, 0.7);
		for (const x of [
			[0, 0],
			[3.9, 0.2],
			[2, 4],
			[2.4, 2.6]
		]) {
			const d = centres.map((c) => Math.hypot(c[0] - x[0], c[1] - x[1]));
			const p = predictProbaSoftmax(m, x);
			expect(p.indexOf(Math.max(...p))).toBe(d.indexOf(Math.min(...d)));
		}
	});
});
