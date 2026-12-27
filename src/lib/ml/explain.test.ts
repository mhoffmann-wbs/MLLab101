import { describe, expect, it } from 'vitest';
import { boostPredict, fitBoosting } from './ensemble.ts';
import {
	allOrders,
	centerIce,
	coalitionValue,
	decide,
	dropColumn,
	dropColumnImportance,
	equalizeThresholds,
	minimaxThresholds,
	ensembleImportances,
	groupRates,
	orderContributions,
	partialDependence,
	pdGrid,
	permutationImportance,
	randomPermutations,
	shapleyValues,
	treeImportances,
	type Predict
} from './explain.ts';
import type { Matrix } from './linalg.ts';
import { fitLogistic, predictProba } from './logistic.ts';
import { accuracy, logLoss } from './metrics.ts';
import { expectClose, fx } from './testing.ts';
import { growTree, treePredict } from './tree.ts';

const e = fx.explain;
const X = e.X as Matrix;
const p = X[0].length;
const tree3 = growTree(X, e.y, { maxDepth: 3 });
const treeClass: Predict = (Z) => Z.map((r) => treePredict(tree3, r));
const gb = fitBoosting(X, e.y, {
	loss: 'log_loss',
	nStages: e.boosting.nStages,
	learningRate: e.boosting.learningRate,
	maxDepth: e.boosting.maxDepth
});
const gbProba: Predict = (Z) => Z.map((r) => boostPredict(gb, r));

const closeAll = (a: number[], b: number[], rel = 1e-9, abs = 1e-12) => {
	expect(a).toHaveLength(b.length);
	a.forEach((v, i) => expectClose(v, b[i], rel, abs));
};

describe('permutation importance', () => {
	it('matches sklearn given the same shuffles', () => {
		const r = permutationImportance(treeClass, e.Xtest as Matrix, e.ytest, accuracy, {
			permutations: e.permutation.permutations
		});
		expectClose(r.baseline, e.permutation.baseline);
		r.importances.forEach((row, j) => closeAll(row, e.permutation.importances[j]));
		closeAll(r.mean, e.permutation.mean);
		closeAll(r.std, e.permutation.std);
	});

	it('default shuffles are seeded permutations', () => {
		const perms = randomPermutations(10, 3, 7);
		expect(perms).toEqual(randomPermutations(10, 3, 7));
		for (const q of perms) expect([...q].sort((a, b) => a - b)).toEqual([...Array(10).keys()]);
		const r = permutationImportance(treeClass, X, e.y, accuracy, { features: [4] });
		expect(r.importances).toHaveLength(1);
		expect(r.importances[0]).toHaveLength(5);
	});
});

describe('drop-column importance', () => {
	it('refits a logistic regression without each column and matches sklearn (negative log loss)', () => {
		// logistic refits: boosting would hit ties between equally good splits on this small set
		const fit = (Z: Matrix, y: ArrayLike<number>): Predict => {
			const lr = fitLogistic(Z, y);
			return (W) => W.map((r) => predictProba(lr, r));
		};
		const negLogLoss = (y: ArrayLike<number>, q: ArrayLike<number>) => -logLoss(y, q);
		const d = dropColumnImportance(fit, X, e.y, e.Xtest as Matrix, e.ytest, negLogLoss);
		// sklearn's lbfgs stops ~1e-7 short of Newton's optimum on the unscaled noise column
		expectClose(d.baseline, e.dropColumn.baseline, 1e-6);
		closeAll(d.scores, e.dropColumn.scores, 1e-6);
		closeAll(d.importances, e.dropColumn.importances, 1e-3, 1e-6);
		expect(d.predictions).toHaveLength(p);
		expect(d.basePredictions).toHaveLength(e.ytest.length);
	});

	it('dropColumn removes exactly one column', () => {
		expect(
			dropColumn(
				[
					[1, 2, 3],
					[4, 5, 6]
				],
				1
			)
		).toEqual([
			[1, 3],
			[4, 6]
		]);
	});
});

describe('impurity importance', () => {
	it('a depth-3 tree matches sklearn feature_importances_', () => {
		closeAll(treeImportances(tree3, p), e.mdi.tree3);
	});

	it('boosting with a minimum leaf size matches sklearn', () => {
		const b = fitBoosting(X, e.y, {
			nStages: 20,
			maxDepth: 2,
			minSamplesLeaf: e.boostingLeaf.minSamplesLeaf
		});
		closeAll(
			(e.Xtest as Matrix).map((r) => boostPredict(b, r)),
			e.boostingLeaf.proba,
			1e-9
		);
	});

	it('gradient boosting averages raw tree importances, as sklearn', () => {
		closeAll(ensembleImportances(gb.stages, p, false), e.mdi.boosting, 1e-7);
	});
});

describe('partial dependence', () => {
	for (const [f, c] of Object.entries(e.pd)) {
		it(`feature ${f}: grid, ICE and average match sklearn`, () => {
			const j = Number(f);
			const grid = pdGrid(
				X.map((r) => r[j]),
				c.resolution
			);
			closeAll(grid, c.grid);
			const r = partialDependence(gbProba, X, j, grid);
			closeAll(r.average, c.average, 1e-7);
			r.ice.forEach((row, i) => closeAll(row, c.ice[i], 1e-7));
		});
	}

	it('centred ICE lines start at 0 and average to the shifted PD curve', () => {
		const r = partialDependence(gbProba, X, 0);
		const c = centerIce(r);
		for (const l of c.ice) expect(l[0]).toBe(0);
		const avg = r.grid.map((_, k) => c.ice.reduce((s, l) => s + l[k], 0) / c.ice.length);
		closeAll(c.average, avg, 1e-9, 1e-12);
		closeAll(
			c.average,
			r.average.map((v) => v - r.average[0]),
			1e-12,
			1e-15
		);
	});
});

describe('Shapley values', () => {
	const bg = e.shapley.background as Matrix;

	it('match an average over all orders computed in Python', () => {
		for (const c of e.shapley.rows) {
			const s = shapleyValues(gbProba, c.x, bg);
			expectClose(s.base, c.base, 1e-7);
			expectClose(s.prediction, c.prediction, 1e-7);
			closeAll(s.values, c.values, 1e-7, 1e-10);
		}
	});

	it('equal the mean of the order contributions, and add up to prediction − base', () => {
		const x = e.shapley.rows[0].x;
		const small = bg.map((r) => r.slice(0, 3));
		const f: Predict = (Z) => Z.map((r) => boostPredict(gb, [...r, x[3], x[4]]));
		const s = shapleyValues(f, x.slice(0, 3), small);
		const orders = allOrders(3);
		expect(orders).toHaveLength(6);
		const mean = [0, 0, 0];
		for (const o of orders) {
			const oc = orderContributions(f, x.slice(0, 3), small, o);
			expectClose(
				oc.contributions.reduce((a, b) => a + b, 0),
				s.prediction - s.base,
				1e-12
			);
			oc.contributions.forEach((v, j) => (mean[j] += v / orders.length));
		}
		closeAll(s.values, mean, 1e-12, 1e-14);
	});

	it('for a linear model reduce to w·(x − mean of the background)', () => {
		const w = [0.5, -2, 3];
		const lin: Predict = (Z) => Z.map((r) => 1 + r[0] * w[0] + r[1] * w[1] + r[2] * w[2]);
		const B = [
			[1, 2, 3],
			[4, 0, 1],
			[2, 2, 2]
		];
		const x = [3, 1, 0];
		const s = shapleyValues(lin, x, B);
		s.values.forEach((v, j) => expectClose(v, w[j] * (x[j] - (B[0][j] + B[1][j] + B[2][j]) / 3)));
		expectClose(coalitionValue(lin, x, B, []), s.base);
	});
});

describe('group rates', () => {
	it('match per-group confusion matrices from sklearn', () => {
		const g = e.groups;
		const r = groupRates(g.y, g.pred, g.group);
		expect(r).toHaveLength(g.rates.length);
		r.forEach((ri, k) => {
			for (const key of Object.keys(g.rates[k]) as (keyof typeof ri)[]) {
				expectClose(ri[key], g.rates[k][key]);
			}
		});
	});

	it('precision is NaN when nobody in a group is selected', () => {
		expect(groupRates([1, 0], [0, 0], [0, 0])[0].precision).toBeNaN();
	});
});

describe('equalizeThresholds', () => {
	// group 1 scores lower for the same outcome
	const proba = [0.9, 0.8, 0.7, 0.4, 0.3, 0.6, 0.5, 0.4, 0.2, 0.1];
	const y = [1, 1, 1, 0, 0, 1, 1, 0, 0, 0];
	const group = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

	it('one threshold for both groups selects them at different rates', () => {
		const r = groupRates(y, decide(proba, group, [0.65, 0.65]), group);
		expect(r[0].selectionRate).toBeCloseTo(0.6);
		expect(r[1].selectionRate).toBeCloseTo(0);
	});

	it('per-group thresholds equalise the chosen criterion', () => {
		for (const c of ['selectionRate', 'tpr', 'precision'] as const) {
			const best = equalizeThresholds(proba, y, group, c);
			expect(best.gap).toBeLessThanOrEqual(0.05 + 1e-12);
			expect(best.thresholds[1]).toBeLessThanOrEqual(best.thresholds[0]);
		}
		const tpr = equalizeThresholds(proba, y, group, 'tpr');
		expect(tpr.accuracy).toBe(1);
		// a strict tolerance falls back to the smallest gap there is
		expect(equalizeThresholds(proba, y, group, 'precision', { tolerance: 0 }).gap).toBe(0);
	});
});

describe('minimaxThresholds', () => {
	const proba = [0.9, 0.8, 0.7, 0.4, 0.3, 0.6, 0.5, 0.4, 0.2, 0.1];
	const y = [1, 1, 1, 0, 0, 1, 1, 0, 0, 0];
	const group = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];

	it('finds the smallest largest gap over the three criteria above an accuracy floor', () => {
		const r = minimaxThresholds(proba, y, group, { minAccuracy: 0.9 })!;
		// base rates 0.6 vs 0.4: even a perfect rule (equal TPR and precision) approves the
		// groups at different rates, so the largest gap is the base-rate difference
		expect(r.accuracy).toBe(1);
		expect(r.gap).toBeCloseTo(0.2, 12);
		expect(r.rates[0].tpr - r.rates[1].tpr).toBe(0);
		expect(minimaxThresholds(proba, y, group)!.gap).toBeLessThan(0.2);
		expect(minimaxThresholds(proba, y, group, { minAccuracy: 1.01 })).toBeUndefined();
	});
});
