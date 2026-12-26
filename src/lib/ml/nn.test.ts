import { describe, expect, it } from 'vitest';
import digits from '#lib/data/digits.json';
import {
	correlate2d,
	fitKernel,
	kernelMse,
	kernelMseGradient,
	kernelPath,
	maxPool,
	reluGrid,
	sumOfRelus,
	sumOfRelusGradient,
	sumOfRelusMse,
	sumOfRelusPath,
	toGrid
} from './conv.ts';
import {
	backprop,
	flattenLayers,
	initMlp,
	layerSizes,
	mlpGradient,
	mlpLoss,
	predictOutput,
	targetRows,
	trainPath,
	withParams,
	type Activation,
	type Mlp,
	type OutputActivation
} from './nn.ts';
import { optimizePath, type OptimizerConfig } from './optimizers.ts';
import { perceptronErrors, perceptronPath } from './perceptron.ts';
import { createRng } from './rng.ts';
import { banana, ravine, twoValleys } from './surfaces.ts';
import {
	CITRUS_BOUNDS,
	citrus,
	citrusGrams,
	CITRUS_GRAMS_BOUNDS,
	stairwell
} from '#lib/data/neural.ts';
import { standardize } from './linear.ts';
import { expectClose, fx } from './testing.ts';

type Case = (typeof fx.mlp)[number];

function caseData(c: Case) {
	if ('X' in c) return { X: c.X as number[][], y: c.y as number[] };
	const n = (c as { n: number }).n;
	return {
		X: digits.images.slice(0, n).map((r) => r.map((v) => v / 16)),
		y: digits.labels.slice(0, n)
	};
}

function caseNet(c: Case): Mlp {
	return {
		layers: c.init.map((l) => ({ W: l.W.map((r) => r.slice()), b: l.b.slice() })),
		activation: c.activation as Activation,
		output: c.output as OutputActivation
	};
}

function caseOptimizer(c: Case): OptimizerConfig {
	if (c.solver === 'adam') return { kind: 'adam', learningRate: c.learningRate };
	if (c.momentum === 0) return { kind: 'sgd', learningRate: c.learningRate };
	return {
		kind: c.nesterov ? 'nesterov' : 'momentum',
		learningRate: c.learningRate,
		momentum: c.momentum
	};
}

describe('MLP (vs sklearn MLPClassifier / MLPRegressor)', () => {
	for (const c of fx.mlp) {
		it(`${c.name}: loss curve and final weights`, () => {
			const { X, y } = caseData(c);
			const net = caseNet(c);
			const Y = targetRows(net.output, y);
			const path = trainPath(net, X, Y, {
				optimizer: caseOptimizer(c),
				epochs: c.epochs,
				alpha: c.alpha,
				batchSize: c.batchSize
			});
			expect(path).toHaveLength(c.epochs + 1);
			// sklearn's loss_curve_ is the loss before each epoch's update; with minibatches it is
			// the running mean over the batches, so it only matches for a full batch
			if (c.batchSize === X.length)
				c.lossCurve.forEach((l, k) => expectClose(path[k].loss, l, 1e-9));
			const final = path.at(-1)!.net;
			expect(layerSizes(final)).toEqual(layerSizes(net));
			flattenLayers(final.layers).forEach((w, i) =>
				expectClose(w, flattenLayers(c.final)[i], 1e-8, 1e-12)
			);
			// predict_proba gives [P(0), P(1)] for binary classes; the network outputs P(1) only
			const expected = c.output === 'logistic' ? c.output0.slice(1) : c.output0;
			predictOutput(final, X[0]).forEach((p, k) => expectClose(p, expected[k], 1e-8));
		});
	}

	it('backprop gradients match finite differences (with L2 penalty)', () => {
		const rng = createRng(5);
		for (const [act, out] of [
			['tanh', 'logistic'],
			['logistic', 'softmax'],
			['relu', 'identity']
		] as [Activation, OutputActivation][]) {
			const net = initMlp([3, 4, 3, out === 'softmax' ? 2 : 1], act, out, rng);
			const X = Array.from({ length: 6 }, () => [rng.normal(), rng.normal(), rng.normal()]);
			const labels = X.map((_, i) => i % 2);
			const Y = out === 'identity' ? X.map((r) => [r[0] + r[1] - r[2]]) : targetRows(out, labels);
			const alpha = 0.3;
			const { loss, grads } = mlpGradient(net, X, Y, alpha);
			expectClose(loss, mlpLoss(net, X, Y, alpha), 1e-12);
			const p = flattenLayers(net.layers);
			const g = flattenLayers(grads);
			const h = 1e-6;
			p.forEach((_, i) => {
				const up = p.slice();
				const dn = p.slice();
				up[i] += h;
				dn[i] -= h;
				const fd =
					(mlpLoss(withParams(net, up), X, Y, alpha) - mlpLoss(withParams(net, dn), X, Y, alpha)) /
					(2 * h);
				expectClose(g[i], fd, 1e-5, 1e-7);
			});
		}
	});

	it('backprop keeps every intermediate number of one sample', () => {
		const c = fx.mlp[0];
		const net = caseNet(c);
		const bp = backprop(net, [1, 0], [1]);
		expect(bp.a).toHaveLength(3);
		expect(bp.delta[1][0]).toBeCloseTo(bp.a[2][0] - 1, 15);
		const W2 = net.layers[1].W;
		bp.delta[0].forEach((d, i) =>
			expectClose(d, W2[i][0] * bp.delta[1][0] * (1 - bp.a[1][i] ** 2), 1e-14)
		);
		expect(bp.grads[0].W[1]).toEqual([0, 0]); // input 2 is 0, so its weights get no gradient
	});

	it('Glorot initialisation stays inside the bound', () => {
		const net = initMlp([64, 10, 10], 'relu', 'softmax', createRng(1));
		const bound = Math.sqrt(6 / 74);
		for (const row of net.layers[0].W) for (const w of row) expect(Math.abs(w)).toBeLessThan(bound);
		const lg = initMlp([2, 2, 1], 'logistic', 'logistic', createRng(1));
		for (const w of flattenLayers(lg.layers)) expect(Math.abs(w)).toBeLessThan(Math.sqrt(2 / 4));
	});

	it('shuffled minibatches are reproducible from the seed', () => {
		const c = fx.mlp[0];
		const { X, y } = caseData(c);
		const run = () =>
			trainPath(caseNet(c), X, targetRows('logistic', y), {
				optimizer: { kind: 'sgd', learningRate: 0.3 },
				epochs: 5,
				batchSize: 2,
				shuffle: true,
				rng: createRng(9)
			}).at(-1)!.loss;
		expect(run()).toBe(run());
	});
});

describe('optimisers (vs sklearn SGDOptimizer / AdamOptimizer)', () => {
	const grad = ([x, y]: readonly number[]) => [
		-2 * (1 - x) - 20 * x * (y - x * x),
		10 * (y - x * x)
	];
	for (const c of fx.optimizers.cases) {
		it(c.config.kind, () => {
			const path = optimizePath(
				c.config as OptimizerConfig,
				grad,
				fx.optimizers.start,
				fx.optimizers.steps
			);
			path.forEach((p, k) => p.forEach((v, j) => expectClose(v, c.path[k][j], 1e-10, 1e-13)));
		});
	}
});

describe('perceptron (vs sklearn Perceptron, shuffle=False)', () => {
	it('weights after each epoch', () => {
		const { X, y, eta, start, epochs } = fx.perceptron;
		const path = perceptronPath(X, y, start, { eta, maxEpochs: epochs.length });
		epochs.forEach((e, k) => {
			const last = path.filter((s) => s.epoch === k + 1).at(-1)!.model;
			last.weights.forEach((w, j) => expectClose(w, e.weights[j], 1e-12, 1e-12));
			expectClose(last.intercept, e.intercept, 1e-12, 1e-12);
			expect(perceptronErrors(last, X, y)).toBe(e.errors);
		});
	});

	it('raw grams vs standardised: same final weights and epochs as sklearn', () => {
		const { X, y, mean, sd, cases } = fx.perceptronUnits;
		const { Z, mean: m, sd: s } = standardize(X);
		m.forEach((v, j) => expectClose(v, mean[j], 1e-12, 1e-12));
		s.forEach((v, j) => expectClose(v, sd[j], 1e-12, 1e-12));
		for (const c of cases) {
			const raw = {
				weights: c.start.weights.map((w, j) => w / sd[j]),
				intercept:
					c.start.intercept - c.start.weights.reduce((a, w, j) => a + (w * mean[j]) / sd[j], 0)
			};
			for (const [Xm, start, ref] of [
				[X, raw, c.raw],
				[Z, c.start, c.scaled]
			] as const) {
				const path = perceptronPath(Xm, y, start, { eta: c.eta, maxEpochs: 20000 });
				const last = path.at(-1)!;
				// sklearn's count: the epoch after which every sample is on its side
				expect(last.epoch - 1).toBe(ref.epochs);
				last.model.weights.forEach((w, j) => expectClose(w, ref.weights[j], 1e-9, 1e-9));
				expectClose(last.model.intercept, ref.intercept, 1e-9, 1e-9);
				expect(perceptronErrors(last.model, Xm, y)).toBe(ref.errors);
			}
		}
	});

	it('citrusGrams: thousands of raw epochs, a few standardised', () => {
		const X = citrusGrams.map((p) => [p.x1, p.x2]);
		const y = citrusGrams.map((p) => p.label);
		const { Z, mean, sd } = standardize(X);
		const start = { weights: [1 / sd[0], 0], intercept: -mean[0] / sd[0] };
		const raw = perceptronPath(X, y, start, { eta: 0.1, maxEpochs: 10000 }).at(-1)!;
		const std = perceptronPath(Z, y, { weights: [1, 0], intercept: 0 }, { eta: 0.1 }).at(-1)!;
		expect(raw.epoch).toBe(3203);
		expect(std.epoch).toBe(3);
		expect(perceptronErrors(raw.model, X, y)).toBe(0);
		expect(perceptronErrors(std.model, Z, y)).toBe(0);
		for (const p of citrusGrams) {
			expect(p.x1).toBeGreaterThan(CITRUS_GRAMS_BOUNDS[0][0]);
			expect(p.x1).toBeLessThan(CITRUS_GRAMS_BOUNDS[0][1]);
		}
	});

	it('stops after an epoch without updates on separable data', () => {
		const X = [
			[0, 0],
			[1, 0],
			[3, 3],
			[4, 3]
		];
		const path = perceptronPath(X, [0, 0, 1, 1], { weights: [0, 0], intercept: 0 });
		const last = path.at(-1)!;
		expect(perceptronErrors(last.model, X, [0, 0, 1, 1])).toBe(0);
		expect(path.filter((s) => s.epoch === last.epoch).every((s) => !s.updated)).toBe(true);
	});
});

describe('convolution (vs scipy.signal.correlate2d)', () => {
	const { image, kernels, cases } = fx.conv;
	for (const c of cases) {
		it(`${c.kernel}, ${c.mode}`, () => {
			const k = kernels[c.kernel as keyof typeof kernels];
			const map = correlate2d(image, k, c.mode as 'valid' | 'same');
			expect(map.length).toBe(c.map.length);
			map.forEach((row, r) => row.forEach((v, j) => expectClose(v, c.map[r][j], 1e-12, 1e-12)));
			const pooled = maxPool(reluGrid(map));
			pooled.forEach((row, r) =>
				row.forEach((v, j) => expectClose(v, c.pooled[r][j], 1e-12, 1e-12))
			);
		});
	}
});

describe('loss surfaces', () => {
	it('twoValleys: a shallow valley at 0.60 and a ridge at 1.32 beside the deep one', () => {
		const { f, grad, localMin, saddle, min } = twoValleys;
		expect(min[0]).toBeCloseTo(-1.0356, 4);
		expect(localMin[0]).toBeCloseTo(0.9601, 4);
		expect(grad(localMin)[0]).toBeCloseTo(0, 12);
		expect(grad(saddle)[0]).toBeCloseTo(0, 12);
		expect(f(localMin)).toBeCloseTo(0.6, 2);
		expect(f(saddle)).toBeCloseTo(1.317, 3);
		const end = (cfg: OptimizerConfig) => optimizePath(cfg, grad, twoValleys.start, 100).at(-1)!;
		expect(end({ kind: 'sgd', learningRate: 0.05 })[0]).toBeCloseTo(localMin[0], 4);
		expect(end({ kind: 'momentum', learningRate: 0.05, momentum: 0.7 })[0]).toBeCloseTo(min[0], 3);
	});

	for (const [name, s] of Object.entries({ ravine, banana, twoValleys })) {
		it(`${name}: gradient matches finite differences, minimum is stationary`, () => {
			const h = 1e-6;
			for (const p of [s.start, [0.3, -0.7], [1.5, 2]]) {
				const g = s.grad(p);
				[0, 1].forEach((j) => {
					const up = p.slice();
					const dn = p.slice();
					up[j] += h;
					dn[j] -= h;
					expectClose(g[j], (s.f(up) - s.f(dn)) / (2 * h), 1e-6, 1e-7);
				});
			}
			expect(s.grad(s.min)).toEqual([0, 0].map((v) => expect.closeTo(v, 12)));
			expect(s.f(s.min)).toBeCloseTo(0, 12);
		});
	}

	it('ravine: momentum beats the best plain gradient descent by orders of magnitude', () => {
		const run = (cfg: OptimizerConfig) =>
			ravine.f(optimizePath(cfg, ravine.grad, ravine.start, 30).at(-1)!);
		const bestSgd = Math.min(
			...[0.02, 0.05, 0.07].map((lr) => run({ kind: 'sgd', learningRate: lr }))
		);
		expect(run({ kind: 'momentum', learningRate: 0.1, momentum: 0.5 })).toBeLessThan(
			bestSgd / 1000
		);
		expect(run({ kind: 'sgd', learningRate: 0.09 })).toBeGreaterThan(ravine.f(ravine.start));
	});
});

describe('neural datasets', () => {
	it('citrus is linearly separable: the perceptron reaches zero errors', () => {
		const X = citrus.map((p) => [p.x1, p.x2]);
		const y = citrus.map((p) => p.label);
		const path = perceptronPath(
			X,
			y,
			{ weights: [0, 0], intercept: 0 },
			{ eta: 0.1, maxEpochs: 200 }
		);
		expect(perceptronErrors(path.at(-1)!.model, X, y)).toBe(0);
		for (const p of citrus) {
			expect(p.x1).toBeGreaterThan(CITRUS_BOUNDS[0][0]);
			expect(p.x1).toBeLessThan(CITRUS_BOUNDS[0][1]);
			expect(p.x2).toBeGreaterThan(CITRUS_BOUNDS[1][0]);
			expect(p.x2).toBeLessThan(CITRUS_BOUNDS[1][1]);
		}
	});

	it('the stairwell light is XOR', () => {
		for (const p of stairwell) expect(p.label).toBe(p.x1 ^ p.x2);
	});
});

describe('fitting a kernel', () => {
	const imgs = [0, 1, 2].map((i) => toGrid(digits.images[i].map((v) => v / 16)));
	const hidden = [
		[1, 0, -1],
		[2, 0, -2],
		[1, 0, -1]
	];
	const targets = imgs.map((g) => correlate2d(g, hidden));

	it('least squares recovers the kernel that made the target', () => {
		fitKernel(imgs, targets)
			.flat()
			.forEach((w, i) => expectClose(w, hidden.flat()[i], 1e-9, 1e-9));
		expect(kernelMse(imgs, targets, hidden)).toBe(0);
	});

	it('the gradient matches finite differences and descent approaches the fit', () => {
		const start = [
			[0, 0, 0],
			[0, 1, 0],
			[0, 0, 0]
		];
		const g = kernelMseGradient(imgs, targets, start).flat();
		const h = 1e-6;
		g.forEach((gi, q) => {
			const up = start.flat();
			const dn = start.flat();
			up[q] += h;
			dn[q] -= h;
			const K = (v: number[]) => [v.slice(0, 3), v.slice(3, 6), v.slice(6)];
			expectClose(
				gi,
				(kernelMse(imgs, targets, K(up)) - kernelMse(imgs, targets, K(dn))) / (2 * h),
				1e-6,
				1e-8
			);
		});
		const path = kernelPath(imgs, targets, start, { kind: 'adam', learningRate: 0.1 }, 300);
		expect(kernelMse(imgs, targets, path.at(-1)!)).toBeLessThan(
			kernelMse(imgs, targets, start) / 100
		);
	});
});

describe('two kernels with ReLU, summed (scipy reference)', () => {
	const f = fx.sumOfRelus as {
		images: number[][][];
		kernels: number[][][];
		targets: number[][][];
		out0: number[][];
		mse: number;
		grads: number[][][];
	};

	it('output, MSE and gradient match the scipy computation', () => {
		sumOfRelus(f.images[0], f.kernels)
			.flat()
			.forEach((v, i) => expectClose(v, f.out0.flat()[i], 1e-12, 1e-12));
		expectClose(sumOfRelusMse(f.images, f.targets, f.kernels), f.mse, 1e-12);
		sumOfRelusGradient(f.images, f.targets, f.kernels).forEach((g, m) =>
			g.flat().forEach((v, i) => expectClose(v, f.grads[m].flat()[i], 1e-10, 1e-12))
		);
	});

	it('a kernel and its negative reproduce |K ⋆ x| exactly, and Adam moves towards it', () => {
		const sobel = [
			[-1, 0, 1],
			[-2, 0, 2],
			[-1, 0, 1]
		];
		const neg = sobel.map((r) => r.map((v) => -v));
		expect(sumOfRelusMse(f.images, f.targets, [sobel, neg])).toBeLessThan(1e-28);
		const path = sumOfRelusPath(
			f.images,
			f.targets,
			f.kernels,
			{ kind: 'adam', learningRate: 0.05 },
			300
		);
		expect(path).toHaveLength(301);
		expect(sumOfRelusMse(f.images, f.targets, path.at(-1)!)).toBeLessThan(
			sumOfRelusMse(f.images, f.targets, f.kernels) / 10
		);
	});
});
