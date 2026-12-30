import { describe, expect, it } from 'vitest';
import {
	balancedAccuracy,
	bestConstant,
	bestStrategy,
	constantMae,
	constantMse,
	countsOf,
	drawPredictions,
	expectedScores,
	flagProbability,
	medianOf,
	meanBaseline,
	r2Of,
	runningConstant,
	scoresOf
} from './baseline.ts';
import { meanOf } from './evaluation.ts';
import { createRng } from './rng.ts';
import { expectClose, fx } from './testing.ts';

const F = fx.dummy;

describe('regression baselines (DummyRegressor)', () => {
	it.each(F.regression.map((c, i) => [i, c] as const))('case %i: constants and losses', (_, c) => {
		expectClose(meanBaseline.fit(c.y), c.mean, 1e-12);
		expectClose(medianOf(c.y), c.median, 1e-12);
		expectClose(constantMse(c.c, c.y), c.mseC, 1e-12);
		expectClose(constantMae(c.c, c.y), c.maeC, 1e-12);
		expectClose(constantMse(c.mean, c.y), c.mseMean, 1e-12);
		expectClose(constantMae(c.median, c.y), c.maeMedian, 1e-12);
		expectClose(meanBaseline.loss(c.mean, c.y), c.mseMean, 1e-12);
	});

	it.each(F.regression.map((c, i) => [i, c] as const))('case %i: R² against the mean', (_, c) => {
		expectClose(r2Of(c.y, new Array(c.y.length).fill(c.c)), c.r2C, 1e-10);
		expectClose(r2Of(c.y, new Array(c.y.length).fill(c.mean)), c.r2Mean, 1e-10, 1e-12);
		expectClose(r2Of(c.y, c.linPred), c.r2Linear, 1e-10);
	});

	it('the mean minimises the MSE and the median the MAE', () => {
		const y = F.regression[1].y;
		for (const loss of ['mse', 'mae'] as const) {
			const best = bestConstant(y, loss);
			const f = loss === 'mse' ? constantMse : constantMae;
			for (const d of [-50, -1, 1, 50]) expect(f(best + d, y)).toBeGreaterThanOrEqual(f(best, y));
		}
	});

	it('fitted on a training split, scored on a test split (R² against the test mean)', () => {
		const s = F.split;
		const train = s.y.slice(0, s.nTrain);
		const test = s.y.slice(s.nTrain);
		const mean = bestConstant(train, 'mse');
		const median = bestConstant(train, 'mae');
		expectClose(mean, s.mean, 1e-12);
		expectClose(median, s.median, 1e-12);
		expectClose(r2Of(test, new Array(test.length).fill(mean)), s.r2MeanTest, 1e-10);
		expectClose(r2Of(test, new Array(test.length).fill(median)), s.r2MedianTest, 1e-10);
		expectClose(constantMse(mean, test), s.mseMeanTest, 1e-12);
		expectClose(constantMae(median, test), s.maeMedianTest, 1e-12);
		expectClose(r2Of(test, s.linPredTest), s.r2LinearTest, 1e-10);
		// a constant from other rows never reaches 0 on the test rows
		expect(r2Of(test, new Array(test.length).fill(mean))).toBeLessThan(0);
	});

	it('the running constant ends at the fitted one', () => {
		const y = F.regression[0].y;
		const path = meanBaseline.path(y);
		expect(path).toHaveLength(y.length);
		expect(path[0]).toBe(y[0]);
		expectClose(path.at(-1)!, meanOf(y), 1e-12);
		expectClose(runningConstant(y, 'mae').at(-1)!, medianOf(y), 1e-12);
	});
});

describe('classification baselines (DummyClassifier)', () => {
	it.each(F.classification.map((c) => [c.nPos, c.nNeg, c] as const))(
		'%i positives, %i negatives: fixed strategies',
		(nPos, nNeg, c) => {
			const y = [...new Array(nPos).fill(1), ...new Array(nNeg).fill(0)];
			const prior = nPos / (nPos + nNeg);
			for (const s of ['most_frequent', 'constant'] as const) {
				const pred = new Array(y.length).fill(flagProbability(s, prior));
				const got = scoresOf(countsOf(y, pred));
				const want = c.fixed[s];
				expectClose(got.accuracy, want.accuracy, 1e-12);
				expectClose(got.balancedAccuracy, want.balancedAccuracy, 1e-12);
				expectClose(got.f1, want.f1, 1e-12);
				// a fixed strategy's expectation is its one and only outcome
				const e = expectedScores(nPos, nNeg, flagProbability(s, prior));
				expectClose(e.accuracy, want.accuracy, 1e-12);
				expectClose(e.f1, want.f1, 1e-12);
			}
		}
	);

	it.each(F.classification.map((c) => [c.nPos, c.nNeg, c] as const))(
		'%i positives, %i negatives: expected scores of random flags',
		(nPos, nNeg, c) => {
			for (const e of Object.values(c.expected)) {
				const got = expectedScores(nPos, nNeg, e.p);
				expectClose(got.accuracy, e.accuracy, 1e-12);
				expectClose(got.f1, e.f1, 1e-10);
				expect(got.balancedAccuracy).toBe(0.5);
			}
		}
	);

	it('balanced accuracy on an arbitrary draw', () => {
		const d = F.draw;
		const c = countsOf(d.y, d.pred);
		expectClose(balancedAccuracy(c), d.balancedAccuracy, 1e-12);
		expectClose(scoresOf(c).f1, d.f1, 1e-12);
		expectClose(scoresOf(c).accuracy, d.accuracy, 1e-12);
	});

	it('the best strategy depends on the metric', () => {
		expect(bestStrategy(20, 80, 'accuracy')).toEqual({ strategy: 'most_frequent', score: 0.8 });
		expect(bestStrategy(20, 80, 'f1').strategy).toBe('constant');
		expectClose(bestStrategy(20, 80, 'f1').score, 1 / 3, 1e-12);
		// every strategy has a balanced accuracy of 0.5; the first one wins the tie
		expect(bestStrategy(20, 80, 'balancedAccuracy')).toEqual({
			strategy: 'most_frequent',
			score: 0.5
		});
	});

	it('draws are seeded and average out at p', () => {
		const a = drawPredictions(2000, 0.2, createRng(5));
		expect(drawPredictions(2000, 0.2, createRng(5))).toEqual(a);
		expect(Math.abs(meanOf(a) - 0.2)).toBeLessThan(0.03);
		expect(drawPredictions(5, 1, createRng(1))).toEqual([1, 1, 1, 1, 1]);
	});
});
