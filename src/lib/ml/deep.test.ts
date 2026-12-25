import { describe, expect, it } from 'vitest';
import {
	batchNormLayer,
	cnnNet,
	createDeepTrainer,
	deepGradient,
	deepParams,
	denseNet,
	evalLoss,
	flattenGrads,
	forwardBatch,
	withDeepParams,
	type ConvLayer,
	type DeepLayer,
	type DeepNet
} from './deep.ts';
import { initMlp } from './nn.ts';
import { createRng } from './rng.ts';
import { expectClose, fx, tfx } from './testing.ts';

const D = tfx.deep;
type Init = { W: number[][]; b: number[] }[];
const dense = ({ W, b }: Init[number]): DeepLayer => ({ kind: 'dense', W, b });
const oneHot = (y: number[], k: number) =>
	y.map((c) => Array.from({ length: k }, (_, j) => +(j === c)));
const expectAllClose = (a: number[], b: number[], rel = 1e-10, abs = 1e-13) => {
	expect(a).toHaveLength(b.length);
	a.forEach((v, i) => expectClose(v, b[i], rel, abs));
};

function bnNet(init: Init, gamma0?: number[], beta0?: number[]): DeepNet {
	const bn0 = batchNormLayer(4);
	if (gamma0 && beta0) Object.assign(bn0, { gamma: gamma0, beta: beta0 });
	return {
		loss: 'bce',
		layers: [
			dense(init[0]),
			bn0,
			{ kind: 'act', fn: 'relu' },
			dense(init[1]),
			batchNormLayer(4),
			{ kind: 'act', fn: 'relu' },
			dense(init[2])
		]
	};
}

describe('deepGradient against PyTorch autograd', () => {
	it('dropout with fixed masks, softmax output and weight decay', () => {
		const c = D.dropout;
		const net: DeepNet = {
			loss: 'softmax',
			layers: [
				dense(c.init[0]),
				{ kind: 'act', fn: 'relu' },
				{ kind: 'dropout', p: c.p },
				dense(c.init[1]),
				{ kind: 'act', fn: 'relu' },
				{ kind: 'dropout', p: c.p },
				dense(c.init[2])
			]
		};
		const g = deepGradient(net, c.X, oneHot(c.y, 3), {
			masks: c.masks,
			weightDecay: c.weightDecay
		});
		expectClose(g.loss, c.loss, 1e-12);
		expectAllClose(flattenGrads(g.grads), c.grads);
	});

	it('batch norm in training mode: loss, gradients, running statistics, evaluation', () => {
		const c = D.batchnorm;
		const net = bnNet(c.init, c.gamma0, c.beta0);
		const g = deepGradient(
			net,
			c.X,
			c.y.map((v) => [v])
		);
		expectClose(g.loss, c.loss, 1e-12);
		expectAllClose(flattenGrads(g.grads), c.grads);
		const bns = g.net.layers.filter((l) => l.kind === 'batchnorm');
		bns.forEach((bn, i) => {
			expectAllClose(bn.runningMean, c.runningMean[i]);
			expectAllClose(bn.runningVar, c.runningVar[i]);
		});
		const out = forwardBatch(g.net, c.Xeval).out.map((r) => r[0]);
		expectAllClose(out, c.evalLogits);
	});

	it('embedding → tanh → dense with mean squared error', () => {
		const c = D.embedding;
		const net: DeepNet = {
			loss: 'mse',
			layers: [
				{ kind: 'embedding', E: c.E },
				dense(c.init[0]),
				{ kind: 'act', fn: 'tanh' },
				dense(c.init[1])
			]
		};
		const g = deepGradient(
			net,
			c.idx.map((i) => [i]),
			c.Y
		);
		expectClose(g.loss, c.loss, 1e-12);
		expectAllClose(flattenGrads(g.grads), c.grads);
	});
});

describe('createDeepTrainer', () => {
	it('matches PyTorch SGD through batch norm: parameters, running statistics, eval loss', () => {
		const c = D.batchnormSgd;
		const t = createDeepTrainer(bnNet(c.init), { X: c.X, Y: c.y.map((v) => [v]) }, null, {
			optimizer: { kind: 'sgd', learningRate: c.learningRate },
			batchSize: c.batchSize
		});
		for (let e = 0; e < c.epochs; e++) t.step();
		expectAllClose(deepParams(t.net), c.params, 1e-9, 1e-12);
		const bns = t.net.layers.filter((l) => l.kind === 'batchnorm');
		bns.forEach((bn, i) => {
			expectAllClose(bn.runningMean, c.runningMean[i], 1e-9, 1e-12);
			expectAllClose(bn.runningVar, c.runningVar[i], 1e-9, 1e-12);
		});
		expectClose(
			evalLoss(
				t.net,
				c.X,
				c.y.map((v) => [v])
			),
			c.evalLoss,
			1e-9
		);
	});

	it('draws dropout masks from the rng, so a seeded run repeats exactly', () => {
		const X = [
			[0, 1],
			[1, 0],
			[1, 1],
			[0, 0]
		];
		const Y = [[1], [1], [0], [0]];
		const run = () => {
			const t = createDeepTrainer(
				denseNet([2, 8, 1], { dropout: 0.5, loss: 'bce' }, createRng(1)),
				{ X, Y },
				null,
				{ optimizer: { kind: 'adam', learningRate: 0.05 }, rng: createRng(9) }
			);
			for (let e = 0; e < 5; e++) t.step();
			return { params: deepParams(t.net), mask: t.lastMasks[0] };
		};
		const a = run();
		expect(run()).toEqual(a);
		expect(a.mask.flat().some((m) => m === 0)).toBe(true);
	});
});

describe('inputGrad', () => {
	it('is the gradient of the loss with respect to the input rows (finite differences)', () => {
		const net = denseNet([2, 5, 3], { act: 'tanh', loss: 'mse' }, createRng(8));
		const X = [
			[0.3, -0.7],
			[1.2, 0.4]
		];
		const Y = [
			[0.1, 0.5, -0.2],
			[0.0, -0.3, 0.8]
		];
		const { inputGrad } = deepGradient(net, X, Y);
		const h = 1e-6;
		X.forEach((row, r) =>
			row.forEach((_, k) => {
				const shift = (d: number) =>
					X.map((x, rr) => x.map((v, kk) => (rr === r && kk === k ? v + d : v)));
				const numeric = (evalLoss(net, shift(h), Y) - evalLoss(net, shift(-h), Y)) / (2 * h);
				expect(Math.abs(inputGrad[r][k] - numeric)).toBeLessThan(1e-9);
			})
		);
	});
});

describe('frozen layers', () => {
	it('keep their parameters while the rest trains', () => {
		const net = denseNet([2, 4, 1], { loss: 'bce' }, createRng(6));
		const X = [
			[0, 1],
			[1, 0],
			[1, 1]
		];
		const t = createDeepTrainer(net, { X, Y: [[1], [1], [0]] }, null, {
			optimizer: { kind: 'adam', learningRate: 0.1 },
			frozen: [0]
		});
		for (let e = 0; e < 5; e++) t.step();
		expect(t.net.layers[0]).toEqual(net.layers[0]);
		expect(t.net.layers[2]).not.toEqual(net.layers[2]);
	});
});

describe('denseNet', () => {
	it("uses initMlp's Glorot draws, in the same order", () => {
		const net = denseNet([2, 3, 1], { loss: 'bce', batchnorm: true, dropout: 0.2 }, createRng(4));
		const mlp = initMlp([2, 3, 1], 'relu', 'identity', createRng(4));
		expect(net.layers.map((l) => l.kind)).toEqual([
			'dense',
			'batchnorm',
			'act',
			'dropout',
			'dense'
		]);
		const denses = net.layers.filter((l) => l.kind === 'dense');
		expect(denses.map((l) => l.W)).toEqual(mlp.layers.map((l) => l.W));
	});

	it('without dropout and batch norm, evaluation equals training mode', () => {
		const net = denseNet([2, 4, 1], { loss: 'bce' }, createRng(2));
		const X = [
			[0.5, -1],
			[2, 0.3]
		];
		expect(forwardBatch(net, X, { train: true }).out).toEqual(forwardBatch(net, X).out);
	});
});

describe('conv and max-pool layers', () => {
	const c = fx.convLayer;
	const conv = (padding: 'same' | 'valid'): ConvLayer => ({
		kind: 'conv',
		inShape: c.inShape as [number, number, number],
		filters: 3,
		k: 3,
		padding,
		K: c.K,
		b: c.b
	});
	const run = (layers: DeepLayer[]) => forwardBatch({ layers, loss: 'mse' }, [c.x]).out[0];

	it.each(['same', 'valid'] as const)(
		'match scipy correlate2d summed over channels (%s)',
		(mode) => {
			expectAllClose(run([conv(mode)]), c[mode], 1e-12, 1e-12);
		}
	);

	it('max pooling 2×2 drops the leftover row, as PyTorch does', () => {
		const pool: DeepLayer = { kind: 'maxpool', inShape: [3, 7, 6], size: 2 };
		expectAllClose(run([conv('same'), pool]), c.pooledSame, 1e-12, 1e-12);
	});

	it('backprop through conv, ReLU, pooling and dense layers matches finite differences', () => {
		const rng = createRng(12);
		const net = cnnNet(
			{
				input: [1, 6, 6],
				blocks: [
					{ filters: 2, k: 3, pool: 2 },
					{ filters: 3, k: 3, pool: 1 }
				],
				hidden: [4],
				outputs: 3,
				loss: 'softmax'
			},
			rng
		);
		const X = Array.from({ length: 3 }, () => Array.from({ length: 36 }, () => rng.normal()));
		const Y = oneHot([0, 2, 1], 3);
		const analytic = flattenGrads(deepGradient(net, X, Y).grads);
		const p0 = deepParams(net);
		const loss = (p: number[]) => evalLoss(withDeepParams(net, p), X, Y);
		const h = 1e-6;
		p0.forEach((_, i) => {
			const up = p0.slice();
			const down = p0.slice();
			up[i] += h;
			down[i] -= h;
			const numeric = (loss(up) - loss(down)) / (2 * h);
			expect(Math.abs(analytic[i] - numeric)).toBeLessThan(1e-7);
		});
	});
});
