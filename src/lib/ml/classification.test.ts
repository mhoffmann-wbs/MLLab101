import { describe, expect, it } from 'vitest';
import {
	addStage,
	boostLoss,
	boostPredict,
	emptyBooster,
	fitBoosting,
	fitForest,
	forestPredict,
	forestProba,
	forestRegress
} from './ensemble.ts';
import { standardize } from './linear.ts';
import { knnLeaveOneOut, knnPredict, knnProba, neighbors } from './knn.ts';
import {
	fitLogistic,
	gradientDescentLogistic,
	logisticObjective,
	logLossLogistic,
	predictProba
} from './logistic.ts';
import { accuracy, confusionMatrix, logLoss } from './metrics.ts';
import {
	fitGaussianNB,
	fitMultinomialNB,
	fitQDA,
	gaussianNLL,
	gaussianProba,
	multinomialProba,
	mvnLogPdf,
	qdaProba
} from './naiveBayes.ts';
import {
	fitSvm,
	functionalMargins,
	marginWidth,
	svmDecision,
	svmLinear,
	svmObjective
} from './svm.ts';
import { expectClose, fx } from './testing.ts';
import {
	bestSplit,
	candidateThresholds,
	evaluateSplit,
	growTree,
	leafCount,
	nodesOf,
	treeDepth,
	treeFromSpec,
	treeGeometry,
	treePredict
} from './tree.ts';

const closeAll = (a: number[], b: number[], rel: number, abs: number) => {
	expect(a).toHaveLength(b.length);
	a.forEach((v, i) => expectClose(v, b[i], rel, abs));
};

describe('metrics', () => {
	it('accuracy, confusion matrix and log loss', () => {
		expect(accuracy([0, 1, 1, 0], [0, 1, 0, 0])).toBe(0.75);
		expect(confusionMatrix([0, 1, 1, 0], [0, 1, 0, 0])).toEqual([
			[2, 0],
			[1, 1]
		]);
		expectClose(logLoss([1, 0], [0.8, 0.4]), -(Math.log(0.8) + Math.log(0.6)) / 2, 1e-15);
		expect(Number.isFinite(logLoss([1], [0]))).toBe(true);
	});
});

describe('logistic regression vs. scikit-learn', () => {
	const c = fx.logistic;
	c.fits.forEach((f) => {
		it(`LogisticRegression(C=${f.C})`, () => {
			const m = fitLogistic(c.X, c.y, { C: f.C as number });
			closeAll(m.weights, f.weights, 1e-6, 1e-8);
			expectClose(m.intercept, f.intercept, 1e-6, 1e-8);
			closeAll(
				c.X.map((r) => predictProba(m, r)),
				f.proba,
				1e-6,
				1e-9
			);
			expectClose(logLossLogistic(m, c.X, c.y), f.logLoss, 1e-8);
		});
	});
	it('manual parameters are scored like sklearn log_loss', () => {
		expectClose(logLossLogistic(c.manual, c.X, c.y), c.manualLogLoss, 1e-12);
	});
	it('the fit minimises the objective', () => {
		const m = fitLogistic(c.X, c.y, { C: 1 });
		const base = logisticObjective(m, c.X, c.y, 1);
		for (const d of [-0.01, 0.01]) {
			expect(logisticObjective({ ...m, intercept: m.intercept + d }, c.X, c.y, 1)).toBeGreaterThan(
				base
			);
			const w = [m.weights[0] + d, m.weights[1]];
			expect(logisticObjective({ ...m, weights: w }, c.X, c.y, 1)).toBeGreaterThan(base);
		}
	});
	it('gradient descent converges to the unpenalised fit and never increases the loss', () => {
		const path = gradientDescentLogistic(
			c.X,
			c.y,
			{ weights: [0, 0], intercept: 0 },
			{ learningRate: 1, steps: 3000 }
		);
		const last = path[path.length - 1];
		closeAll(last.weights, c.fits[0].weights, 1e-5, 1e-6);
		const losses = path.map((m) => logLossLogistic(m, c.X, c.y));
		for (let i = 1; i < losses.length; i++)
			expect(losses[i]).toBeLessThanOrEqual(losses[i - 1] + 1e-12);
	});
});

describe('k-nearest neighbours vs. scikit-learn', () => {
	const c = fx.knn;
	c.fits.forEach((f) => {
		it(`k = ${f.k}`, () => {
			c.queries.forEach((q, i) => {
				const nb = neighbors(c.X, q, f.k);
				expect(nb.map((n) => n.index)).toEqual(f.neighbors[i]);
				closeAll(
					nb.map((n) => n.distance),
					f.distances[i],
					1e-12,
					1e-14
				);
				expect(knnPredict(c.X, c.y, q, f.k, 3)).toBe(f.pred[i]);
				closeAll(knnProba(c.X, c.y, q, f.k, 3), f.proba[i], 1e-15, 1e-15);
			});
		});
	});
	describe('features in different units (cm and g)', () => {
		const u = fx.knnUnits;
		const stats = standardize(u.X);
		u.cases.forEach((c) => {
			it(`k = ${c.k}: leave-one-out raw and with a StandardScaler refitted per fold`, () => {
				expect(knnLeaveOneOut(u.X, u.y, c.k, 3)).toBeCloseTo(c.looRaw, 12);
				expect(knnLeaveOneOut(u.X, u.y, c.k, 3, { scaled: true })).toBeCloseTo(c.looScaled, 12);
			});
			it(`k = ${c.k}: predictions raw and standardised`, () => {
				u.queries.forEach((q, i) => {
					expect(knnPredict(u.X, u.y, q, c.k, 3)).toBe(c.predRaw[i]);
					const z = standardize([q], stats).Z[0];
					expect(knnPredict(stats.Z, u.y, z, c.k, 3)).toBe(c.predScaled[i]);
				});
			});
		});
	});
	it('leave-one-out never counts a point as its own neighbour', () => {
		const X = [[0], [1], [10], [11]];
		const y = [0, 1, 0, 1];
		expect(knnLeaveOneOut(X, y, 1, 2)).toBe(0);
	});
});

describe('decision trees vs. scikit-learn', () => {
	const c = fx.tree;
	c.fits.forEach((f) => {
		it(`${f.criterion}, max depth ${f.maxDepth}`, () => {
			const tree = growTree(c.X, c.y, {
				criterion: f.criterion as 'gini' | 'entropy',
				nClasses: 3,
				maxDepth: f.maxDepth as number
			});
			const nodes = nodesOf(tree);
			expect(nodes).toHaveLength(f.n.length);
			nodes.forEach((node, k) => {
				expect(node.n).toBe(f.n[k]);
				expectClose(node.impurity, f.impurity[k], 1e-9, 1e-12);
				if (f.feature[k] < 0) expect(node.left).toBeUndefined();
				else {
					expect(node.feature).toBe(f.feature[k]);
					// sklearn stores X as float32
					expectClose(node.threshold!, f.threshold[k], 1e-6);
				}
			});
			fx.knn.queries.forEach((q, i) => expect(treePredict(tree, q)).toBe(f.pred[i]));
		});
	});
	it('regression tree (squared error)', () => {
		const r = c.regression;
		const X = r.x.map((v) => [v]);
		const nodes = nodesOf(growTree(X, r.y, { criterion: 'squared_error', maxDepth: 3 }));
		expect(nodes.map((n) => n.n)).toEqual(r.n);
		nodes.forEach((node, k) => {
			expectClose(node.impurity, r.impurity[k], 1e-9, 1e-12);
			expectClose(node.value[0], r.value[k], 1e-9, 1e-12);
			if (r.feature[k] >= 0) expectClose(node.threshold!, r.threshold[k], 1e-6);
		});
	});
	it('a fully grown tree fits its training data', () => {
		const tree = growTree(c.X, c.y, { nClasses: 3 });
		expect(
			accuracy(
				c.y,
				c.X.map((r) => treePredict(tree, r))
			)
		).toBe(1);
	});
	it('your own splits get the same statistics as the best split', () => {
		const idx = c.X.map((_, i) => i);
		const best = bestSplit(c.X, c.y, idx, { nClasses: 3 })!;
		const mine = evaluateSplit(c.X, c.y, idx, best.feature, best.threshold, 'gini', 3);
		expectClose(mine.gain, best.gain, 1e-12);
		expect(mine.left).toEqual(best.left);
		expect(candidateThresholds(c.X, idx, best.feature)).toContain(best.threshold);
		const tree = treeFromSpec(
			c.X,
			c.y,
			{ feature: best.feature, threshold: best.threshold },
			'gini',
			3
		);
		expect(tree.left!.n + tree.right!.n).toBe(c.X.length);
		expect(treeDepth(tree)).toBe(1);
		expect(leafCount(tree)).toBe(2);
	});
	it('geometry clips split lines to their node', () => {
		const tree = treeFromSpec(c.X, c.y, {
			feature: 0,
			threshold: 3,
			left: { feature: 1, threshold: 4 },
			right: null
		});
		const { segments, leaves } = treeGeometry(tree, [
			[0, 6],
			[0, 6]
		]);
		expect(segments).toHaveLength(2);
		expect(segments[1]).toMatchObject({ x1: 0, x2: 3, y1: 4, y2: 4 });
		expect(leaves.map((l) => l.box)).toEqual([
			[
				[0, 3],
				[0, 4]
			],
			[
				[0, 3],
				[4, 6]
			],
			[
				[3, 6],
				[0, 6]
			]
		]);
	});
});

describe('gradient boosting vs. scikit-learn', () => {
	const c = fx.boosting;
	c.classifier.forEach((f) => {
		it(`classifier, depth ${f.maxDepth}, learning rate ${f.learningRate}`, () => {
			const b = fitBoosting(c.X, c.y, {
				loss: 'log_loss',
				nStages: 20,
				learningRate: f.learningRate,
				maxDepth: f.maxDepth
			});
			for (const [s, proba] of Object.entries(f.stages)) {
				closeAll(
					c.X.map((r) => boostPredict(b, r, Number(s))),
					proba,
					1e-9,
					1e-12
				);
			}
		});
	});
	c.regressor.forEach((f) => {
		it(`regressor, depth ${f.maxDepth}, learning rate ${f.learningRate}`, () => {
			const X = c.x.map((v) => [v]);
			const b = fitBoosting(X, c.yr, {
				loss: 'squared_error',
				nStages: 20,
				learningRate: f.learningRate,
				maxDepth: f.maxDepth
			});
			for (const [s, pred] of Object.entries(f.stages)) {
				closeAll(
					X.map((r) => boostPredict(b, r, Number(s))),
					pred,
					1e-9,
					1e-12
				);
			}
		});
	});
	it('a hand-chosen stump also lowers the loss', () => {
		const b0 = emptyBooster(c.y, 'log_loss', 0.5);
		const b1 = addStage(b0, c.X, c.y, { spec: { feature: 0, threshold: 3 } });
		expect(boostLoss(b1, c.X, c.y)).toBeLessThan(boostLoss(b0, c.X, c.y));
	});
});

describe('random forest', () => {
	const c = fx.tree;
	it('is reproducible from its seed and fits the training data well', () => {
		const a = fitForest(c.X, c.y, { nClasses: 3, nTrees: 15, seed: 7 });
		const b = fitForest(c.X, c.y, { nClasses: 3, nTrees: 15, seed: 7 });
		expect(a.trees).toEqual(b.trees);
		expect(
			accuracy(
				c.y,
				c.X.map((r) => forestPredict(a, r))
			)
		).toBeGreaterThan(0.9);
		const p = forestProba(a, c.X[0]);
		expectClose(
			p.reduce((s, v) => s + v, 0),
			1,
			1e-12
		);
	});
	it('without bootstrap and with all features every tree is the plain CART tree', () => {
		const f = fitForest(c.X, c.y, { nClasses: 3, nTrees: 2, bootstrap: false, maxFeatures: 'all' });
		const tree = growTree(c.X, c.y, { nClasses: 3 });
		expect(f.trees[0]).toEqual(tree);
		expect(f.trees[1]).toEqual(tree);
	});
	it('regression forest: without bootstrap it is the regression tree (sklearn fixture)', () => {
		const r = fx.tree.regression;
		const X = r.x.map((v) => [v]);
		const f = fitForest(X, r.y, {
			criterion: 'squared_error',
			nTrees: 3,
			bootstrap: false,
			maxDepth: 3
		});
		const tree = growTree(X, r.y, { criterion: 'squared_error', maxDepth: 3 });
		X.forEach((row) => expectClose(forestRegress(f, row), treePredict(tree, row, true), 1e-12));
		expect(f.trees[0].value[0]).toBeCloseTo(r.value[0], 9);
	});
	it('regression forest: the prediction is the mean of the trees', () => {
		const r = fx.tree.regression;
		const X = r.x.map((v) => [v]);
		const f = fitForest(X, r.y, { criterion: 'squared_error', nTrees: 4, seed: 2 });
		const row = [4.2];
		const mean = f.trees.reduce((s, t) => s + treePredict(t, row, true), 0) / f.trees.length;
		expectClose(forestRegress(f, row), mean, 1e-12);
		expectClose(forestRegress(f, row, 1), treePredict(f.trees[0], row, true), 1e-12);
	});
});

describe('support vector machines vs. scikit-learn', () => {
	const c = fx.svm;
	c.linear.forEach((f) => {
		it(`linear kernel, C = ${f.C}`, () => {
			const m = fitSvm(c.X, c.y, { C: f.C });
			const lin = svmLinear(m);
			// libsvm stops a little short of the optimum, so compare loosely ...
			closeAll(lin.weights, f.weights, 1e-4, 1e-6);
			expectClose(lin.intercept, f.intercept, 1e-4, 1e-6);
			expect(m.supportIndices).toEqual(f.support);
			closeAll(
				c.X.map((r) => svmDecision(m, r)),
				f.decision,
				1e-4,
				1e-4
			);
			// ... and require that our solution is at least as good
			const sk = { weights: f.weights, intercept: f.intercept };
			expect(svmObjective(lin, c.X, c.y, f.C)).toBeLessThanOrEqual(
				svmObjective(sk, c.X, c.y, f.C) + 1e-9
			);
		});
	});
	c.rbf.forEach((f) => {
		it(`RBF kernel, C = ${f.C}, γ = ${f.gamma}`, () => {
			const m = fitSvm(c.X, c.y, { C: f.C, kernel: { type: 'rbf', gamma: f.gamma } });
			expect(m.supportIndices).toHaveLength(f.nSupport);
			closeAll(
				c.queries.map((q) => svmDecision(m, q)),
				f.decision,
				1e-4,
				1e-5
			);
		});
	});
	it('the fit minimises the primal objective; margins and width agree', () => {
		const C = 1;
		const lin = svmLinear(fitSvm(c.X, c.y, { C }));
		const base = svmObjective(lin, c.X, c.y, C);
		for (const d of [-0.01, 0.01]) {
			const w = { ...lin, weights: [lin.weights[0] + d, lin.weights[1]] };
			expect(svmObjective(w, c.X, c.y, C)).toBeGreaterThan(base);
			expect(svmObjective({ ...lin, intercept: lin.intercept + d }, c.X, c.y, C)).toBeGreaterThan(
				base
			);
		}
		expectClose(marginWidth({ weights: [3, 4], intercept: 0 }), 0.4, 1e-15);
		expect(functionalMargins({ weights: [1], intercept: 0 }, [[2], [2]], [1, 0])).toEqual([2, -2]);
	});
});

describe('naive Bayes vs. scikit-learn', () => {
	const c = fx.nb;
	c.multinomial.forEach((f) => {
		it(`MultinomialNB(alpha=${f.alpha})`, () => {
			const m = fitMultinomialNB(c.counts, c.yc, { alpha: f.alpha });
			m.featureLogProb.forEach((row, k) => closeAll(row, f.featureLogProb[k], 1e-12, 1e-14));
			closeAll(m.classLogPrior, f.classLogPrior, 1e-12, 1e-14);
			c.countsQ.forEach((q, i) => closeAll(multinomialProba(m, q), f.proba[i], 1e-9, 1e-12));
		});
	});
	it('GaussianNB', () => {
		const g = c.gaussian;
		const m = fitGaussianNB(g.X, g.y, { nClasses: 3 });
		m.means.forEach((row, k) => closeAll(row, g.means[k], 1e-12, 1e-14));
		m.variances.forEach((row, k) => closeAll(row, g.variances[k], 1e-9, 1e-14));
		g.queries.forEach((q, i) => closeAll(gaussianProba(m, q), g.proba[i], 1e-9, 1e-12));
	});
});

describe('Gaussian naive Bayes vs. QDA on correlated classes (scikit-learn, scipy)', () => {
	const c = fx.nbShells;
	const m = fitGaussianNB(c.X, c.y);
	it('GaussianNB means, variances and the NLL of the fit', () => {
		m.means.forEach((row, k) => closeAll(row, c.means[k], 1e-12, 1e-14));
		m.variances.forEach((row, k) => closeAll(row, c.variances[k], 1e-9, 1e-12));
		expectClose(gaussianNLL(m, c.X, c.y), c.nll, 1e-12);
	});
	it('the NLL scores manual bells, and the fit beats them', () => {
		const manual = { classLogPrior: m.classLogPrior, ...c.manual };
		expectClose(gaussianNLL(manual, c.X, c.y), c.manual.nll, 1e-12);
		expect(gaussianNLL(m, c.X, c.y)).toBeLessThan(c.manual.nll);
	});
	it('QDA means, covariances and probabilities', () => {
		const q = fitQDA(c.X, c.y);
		q.means.forEach((row, k) => closeAll(row, c.qdaMeans[k], 1e-12, 1e-14));
		q.covariances.forEach((cov, k) =>
			cov.forEach((row, a) => closeAll(row, c.qdaCov[k][a], 1e-9, 1e-12))
		);
		expectClose(mvnLogPdf(c.queries[0], q.means[0], q.covariances[0]), c.mvnLogPdf, 1e-12);
		c.queries.forEach((x, i) => closeAll(qdaProba(q, x), c.qdaProba[i], 1e-9, 1e-12));
	});
});

describe('boosting and forest on the day temperatures (numbers quoted in the module text)', async () => {
	const { tempsTrain, tempsTest } = await import('#lib/data/synthetic.ts');
	const X = tempsTrain.map((p) => [p.hour]);
	const y = tempsTrain.map((p) => p.temp);
	const Xt = tempsTest.map((p) => [p.hour]);
	const yt = tempsTest.map((p) => p.temp);
	const mse = (f: (r: number[]) => number, A: number[][], b: number[]) =>
		A.reduce((s, r, i) => s + (b[i] - f(r)) ** 2, 0) / A.length;
	it('boosting at η = 0.3: lowest test error after 36 stumps, then it rises', () => {
		const b = fitBoosting(X, y, { loss: 'squared_error', nStages: 50, learningRate: 0.3 });
		expect(boostLoss(b, X, y, 0)).toBeCloseTo(27.07, 2);
		expect(boostLoss(b, X, y)).toBeCloseTo(0.84, 2);
		expect(boostLoss(b, Xt, yt)).toBeCloseTo(1.79, 2);
		const test = Array.from({ length: 51 }, (_, s) => boostLoss(b, Xt, yt, s));
		const best = test.indexOf(Math.min(...test));
		expect(best).toBe(36);
		expect(test[best]).toBeCloseTo(1.57, 2);
	});
	it('one deep tree vs. a forest of 25 (seed 3), full depth and depth 3', () => {
		const tree = growTree(X, y, { criterion: 'squared_error' });
		expect(mse((r) => treePredict(tree, r, true), X, y)).toBe(0);
		expect(mse((r) => treePredict(tree, r, true), Xt, yt)).toBeCloseTo(3.01, 2);
		const full = fitForest(X, y, { criterion: 'squared_error', nTrees: 50, seed: 3 });
		expect(mse((r) => forestRegress(full, r, 25), Xt, yt)).toBeCloseTo(2.12, 2);
		const d3 = fitForest(X, y, { criterion: 'squared_error', nTrees: 50, maxDepth: 3, seed: 3 });
		expect(mse((r) => forestRegress(d3, r, 25), Xt, yt)).toBeCloseTo(1.49, 2);
	});
});
