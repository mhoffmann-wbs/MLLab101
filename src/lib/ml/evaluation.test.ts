import { describe, expect, it } from 'vitest';
import {
	averagePrecision,
	bestThreshold,
	biasVariance,
	countsAt,
	expectedTestMse,
	f1,
	gridSearch,
	hitProbability,
	kFold,
	learningCurve,
	precision,
	precisionRecallCurve,
	randomSearchCandidates,
	recall,
	rocAuc,
	rocCurve,
	stratifiedKFold,
	thresholdSweep,
	validationCurve
} from './evaluation.ts';
import { createRng } from './rng.ts';
import { accuracy } from './metrics.ts';
import { fitPoly, msePoly, predictPoly } from './poly.ts';
import { fitSvm, svmDecision } from './svm.ts';
import { expectClose, fx } from './testing.ts';

const ev = fx.evaluation;
const closeAll = (a: number[], b: number[], rel = 1e-12, abs = 1e-12) => {
	expect(a.length).toBe(b.length);
	a.forEach((v, i) => expectClose(v, b[i], rel, abs));
};

describe('threshold metrics', () => {
	it('precision, recall and F1 match sklearn at fixed thresholds', () => {
		for (const [th, want] of Object.entries(ev.thresholds)) {
			const c = countsAt(ev.y, ev.scores, Number(th));
			expectClose(precision(c), want.precision);
			expectClose(recall(c), want.recall);
			expectClose(f1(c), want.f1);
		}
	});

	it('ROC curve matches roc_curve with and without dropped points', () => {
		const all = rocCurve(ev.y, ev.scores, { dropIntermediate: false });
		closeAll(all.fpr, ev.roc.fpr);
		closeAll(all.tpr, ev.roc.tpr);
		expect(all.thresholds).toEqual(fx.evaluation.roc.thresholds);
		const dropped = rocCurve(ev.y, ev.scores);
		closeAll(dropped.fpr, ev.rocDropped.fpr);
		closeAll(dropped.tpr, ev.rocDropped.tpr);
		expect(dropped.thresholds).toEqual(ev.rocDropped.thresholds);
	});

	it('AUC, precision-recall curve and average precision match sklearn', () => {
		expectClose(rocAuc(ev.y, ev.scores), ev.auc);
		const pr = precisionRecallCurve(ev.y, ev.scores);
		closeAll(pr.precision, ev.pr.precision);
		closeAll(pr.recall, ev.pr.recall);
		expect(pr.thresholds).toEqual(ev.pr.thresholds);
		expectClose(averagePrecision(ev.y, ev.scores), ev.averagePrecision);
	});

	it('the sweep agrees with countsAt and the best threshold maximises the metric', () => {
		const sweep = thresholdSweep(ev.y, ev.scores);
		for (const p of sweep) {
			const { tp, fp, tn, fn } = countsAt(ev.y, ev.scores, p.threshold);
			expect([p.tp, p.fp, p.tn, p.fn]).toEqual([tp, fp, tn, fn]);
		}
		expect(sweep[0].tp + sweep[0].fp).toBe(0);
		expect(sweep[sweep.length - 1].tn + sweep[sweep.length - 1].fn).toBe(0);
		const best = bestThreshold(ev.y, ev.scores, f1);
		for (const p of sweep) expect(f1(p)).toBeLessThanOrEqual(best.value);
	});
});

describe('cross-validation', () => {
	const tests = (splits: { test: number[] }[]) => splits.map((s) => s.test);

	it('KFold and StratifiedKFold folds match sklearn', () => {
		for (const [k, want] of Object.entries(fx.folds.kfold))
			expect(tests(kFold(fx.folds.n, Number(k)))).toEqual(want);
		for (const [k, want] of Object.entries(fx.folds.stratified))
			expect(tests(stratifiedKFold(fx.folds.y, Number(k)))).toEqual(want);
	});

	it('train and test indices partition the data', () => {
		for (const s of kFold(23, 5))
			expect([...s.train, ...s.test].sort((a, b) => a - b)).toEqual(
				Array.from({ length: 23 }, (_, i) => i)
			);
	});

	const { u, y } = fx.cv;
	const pick = (idx: number[], v: number[]) => idx.map((i) => v[i]);

	it('cross-validated MSE and learning curves of polynomial regression match sklearn', () => {
		for (const d of fx.cv.degrees) {
			const splits = kFold(u.length, 5);
			const foldMse = splits.map(({ train, test }) => {
				const m = fitPoly(pick(train, u), pick(train, y), d.degree);
				return msePoly(m, pick(test, u), pick(test, y));
			});
			closeAll(foldMse, d.foldMse, 1e-9);
			const lc = learningCurve(splits, d.sizes, (train, test) => {
				const m = fitPoly(pick(train, u), pick(train, y), d.degree);
				return {
					train: msePoly(m, pick(train, u), pick(train, y)),
					test: msePoly(m, pick(test, u), pick(test, y))
				};
			});
			lc.train.forEach((row, s) => closeAll(row, d.trainMse[s], 1e-8, 1e-12));
			lc.test.forEach((row, s) => closeAll(row, d.testMse[s], 1e-8));
		}
	});

	it('validation curve over the degree (1–12) matches validation_curve', () => {
		const c = fx.cvDegree;
		const vc = validationCurve(kFold(c.u.length, 5), c.degrees, (d, train, test) => {
			const m = fitPoly(pick(train, c.u), pick(train, c.y), d);
			return {
				train: msePoly(m, pick(train, c.u), pick(train, c.y)),
				test: msePoly(m, pick(test, c.u), pick(test, c.y))
			};
		});
		// Degree 12 on 24 points is ill-conditioned, so allow for solver differences
		vc.train.forEach((row, i) => closeAll(row, c.trainMse[i], 1e-6, 1e-9));
		vc.test.forEach((row, i) => closeAll(row, c.testMse[i], 1e-6));
	});
});

describe('random search candidates', () => {
	it('draws log-uniform values inside the ranges, reproducibly and rounded', () => {
		const ranges = { C: [0.1, 100], gamma: [0.1, 10] } as Record<'C' | 'gamma', [number, number]>;
		const a = randomSearchCandidates(createRng(5), 2000, ranges);
		expect(randomSearchCandidates(createRng(5), 2000, ranges)).toEqual(a);
		for (const d of a) {
			expect(d.C).toBeGreaterThanOrEqual(0.1);
			expect(d.C).toBeLessThanOrEqual(100);
			expect(d.gamma).toBeGreaterThanOrEqual(0.1);
			expect(d.gamma).toBeLessThanOrEqual(10);
			expect(Number(d.C.toPrecision(3))).toBe(d.C);
		}
		// Uniform in log space: a third of the C draws below 1, a half of the gamma draws below 1
		expect(a.filter((d) => d.C < 1).length / a.length).toBeCloseTo(1 / 3, 1);
		expect(a.filter((d) => d.gamma < 1).length / a.length).toBeCloseTo(1 / 2, 1);
	});
	it('hit probability is 1 − (1 − q)^n', () => {
		expect(hitProbability(0.05, 60)).toBeCloseTo(0.954, 3);
		expect(hitProbability(0, 20)).toBe(0);
	});
});

describe('grid search', () => {
	it('mean CV accuracy of an RBF SVM over (C, gamma) matches GridSearchCV', () => {
		const g = fx.gridSearch;
		const splits = stratifiedKFold(g.y, 5);
		const { results, best } = gridSearch(g.params, ({ C, gamma }) =>
			splits.map(({ train, test }) => {
				const m = fitSvm(
					train.map((i) => g.X[i]),
					train.map((i) => g.y[i]),
					{ C, kernel: { type: 'rbf', gamma } }
				);
				const pred = test.map((i) => (svmDecision(m, g.X[i]) > 0 ? 1 : 0));
				return accuracy(
					test.map((i) => g.y[i]),
					pred
				);
			})
		);
		closeAll(
			results.map((r) => r.mean),
			g.mean,
			1e-12
		);
		closeAll(
			results.map((r) => r.std),
			g.std,
			1e-9,
			1e-12
		);
		expect(best).toBe(g.best);
	});
});

describe('bias and variance', () => {
	const bv = fx.biasVariance;

	it('decomposition over resampled training sets matches numpy', () => {
		for (const d of bv.degrees) {
			const preds = bv.samples.map((s) => {
				const m = fitPoly(s.u, s.y, d.degree);
				return bv.grid.map((x) => predictPoly(m, x));
			});
			const r = biasVariance(preds, bv.truth, bv.noiseSd ** 2);
			closeAll(r.meanPred, d.meanPred, 1e-8, 1e-10);
			expectClose(r.bias2, d.bias2, 1e-6, 1e-12);
			expectClose(r.variance, d.variance, 1e-6, 1e-12);
			expectClose(r.total, r.bias2 + r.variance + bv.noiseSd ** 2);
		}
	});

	it('expected test MSE integrates the squared gap plus noise', () => {
		// ∫₋₁¹ x² dx / 2 = 1/3
		expectClose(
			expectedTestMse(
				(x) => x,
				() => 0,
				0.5,
				[-1, 1]
			),
			0.25 + 1 / 3,
			1e-6
		);
	});
});
