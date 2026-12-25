import { describe, expect, it } from 'vitest';
import { targetRows, type Mlp } from './nn.ts';
import { bestEpoch, earlyStopping, trainCurves } from './training.ts';
import { expectClose, fx, tfx } from './testing.ts';

describe('trainCurves', () => {
	const c = fx.trainingCurves;
	const start: Mlp = {
		layers: c.init.map((l) => ({ W: l.W, b: l.b })),
		activation: 'relu',
		output: 'logistic'
	};
	const train = { X: c.Xtrain, Y: targetRows('logistic', c.ytrain, 2) };
	const val = { X: c.Xval, Y: targetRows('logistic', c.yval, 2) };
	const curve = trainCurves(start, train, val, {
		optimizer: { kind: 'adam', learningRate: c.learningRate },
		batchSize: c.batchSize,
		epochs: 40
	});

	it('records the start and one point per epoch', () => {
		expect(curve).toHaveLength(41);
	});

	it('matches sklearn: log loss on both splits after epoch k (minibatches of 7, Adam)', () => {
		for (const { epoch, train: tr, val: va } of c.curve) {
			expectClose(curve[epoch].train, tr, 1e-8);
			expectClose(curve[epoch].val, va, 1e-8);
		}
	});
});

describe('earlyStopping', () => {
	it.each(tfx.earlyStopping.map((c) => [c.name, c] as const))(
		'matches Keras EarlyStopping: %s',
		(_, c) => {
			// Keras sees epochs 1…n; index 0 here is the untrained start, never monitored
			const val = [99, ...c.val];
			const r = earlyStopping(val, { patience: c.patience, minDelta: c.minDelta });
			expect(r.best).toBe(c.best);
			expect(r.stop).toBe(c.stop);
		}
	);

	it('counts the epochs since the last improvement', () => {
		const r = earlyStopping([1, 0.9, 0.8, 0.85, 0.86, 0.7, 0.75], { patience: 5 });
		expect(r.wait).toEqual([0, 0, 0, 1, 2, 0, 1]);
		expect(r.stop).toBeNull();
		expect(r.best).toBe(5);
	});

	it('bestEpoch looks back at the whole curve', () => {
		expect(bestEpoch([1, 0.9, 0.95, 0.5, 0.6])).toBe(3);
	});
});
