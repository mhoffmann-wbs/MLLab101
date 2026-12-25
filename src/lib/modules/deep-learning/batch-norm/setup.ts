import { tidalTrain, tidalVal } from '#lib/data/deep.ts';
import {
	createDeepTrainer,
	deepGradient,
	denseNet,
	forwardBatch,
	type BatchNormLayer,
	type DeepNet,
	type DeepTrainer
} from '#lib/ml/deep.ts';
import { targetRows } from '#lib/ml/nn.ts';
import { createRng } from '#lib/ml/rng.ts';

/** The module's fixed setup: a 2-16-16-16-16-16-16-1 sigmoid network, plain SGD, batches of 20, 100 epochs. */
export const EPOCHS = 100;
export const BATCH_SIZE = 20;
export const HIDDEN = 16;
export const HIDDEN_LAYERS = 6;
export const SIZES = [2, ...Array<number>(HIDDEN_LAYERS).fill(HIDDEN), 1];
export const LRS = [0.1, 0.3, 1] as const;
export const DEFAULTS = { learningRate: 0.3, layer: 3, unit: 0 };
/** Loss values above this are cut off in the chart. */
export const LOSS_TOP = 0.8;
export const LOSS_BOTTOM = 0.3;

const split = (points: typeof tidalTrain) => ({
	X: points.map((p) => [p.x1, p.x2]),
	Y: targetRows(
		'logistic',
		points.map((p) => p.label),
		2
	)
});
export const trainSplit = split(tidalTrain);
export const valSplit = split(tidalVal);
export const valLabels = tidalVal.map((p) => p.label);
/** The first batch of the epoch: the rows every diagnostic below looks at. */
export const firstBatch = {
	X: trainSplit.X.slice(0, BATCH_SIZE),
	Y: trainSplit.Y.slice(0, BATCH_SIZE)
};

export const startNet = (batchnorm: boolean): DeepNet =>
	denseNet(SIZES, { act: 'sigmoid', batchnorm, loss: 'bce' }, createRng(3));

/** One run, advanced epoch by epoch (`step()`), from the shared start. */
export function createRun(learningRate: number, batchnorm: boolean): DeepTrainer {
	return createDeepTrainer(startNet(batchnorm), trainSplit, valSplit, {
		optimizer: { kind: 'sgd', learningRate },
		batchSize: BATCH_SIZE
	});
}

/** Index of hidden layer `k` (1-based) dense layer, batch-norm layer and the output layer in `net.layers`. */
export const denseIndex = (k: number, batchnorm: boolean) => (k - 1) * (batchnorm ? 3 : 2);
export const outputIndex = (batchnorm: boolean) => HIDDEN_LAYERS * (batchnorm ? 3 : 2);

const sd = (v: number[]) => {
	const m = v.reduce((s, a) => s + a, 0) / v.length;
	return Math.sqrt(v.reduce((s, a) => s + (a - m) ** 2, 0) / v.length);
};
const col = (M: number[][], j: number) => M.map((r) => r[j]);

/** Pre-activations z (dense output) of every dense layer on the first batch, training mode. */
export function preActivations(net: DeepNet, batchnorm: boolean): number[][][] {
	const { acts } = forwardBatch(net, firstBatch.X, { train: true });
	return Array.from({ length: HIDDEN_LAYERS }, (_, i) => acts[denseIndex(i + 1, batchnorm) + 1]);
}

export interface LayerStats {
	/** Mean |∂L/∂W| of the 7 dense layers, first batch. */
	gradient: number[];
	/** Spread (biased standard deviation) over the batch of one unit's z, averaged over the units, layers 1–6. */
	spread: number[];
}

export function layerStats(net: DeepNet, batchnorm: boolean): LayerStats {
	const { grads } = deepGradient(net, firstBatch.X, firstBatch.Y);
	const gradient = Array.from({ length: HIDDEN_LAYERS + 1 }, (_, i) => {
		const g = grads[i === HIDDEN_LAYERS ? outputIndex(batchnorm) : denseIndex(i + 1, batchnorm)];
		if (!g || g.kind !== 'dense') return 0;
		const all = g.W.flat();
		return all.reduce((s, v) => s + Math.abs(v), 0) / all.length;
	});
	const spread = preActivations(net, batchnorm).map((Z) => {
		const units = Z[0].length;
		let s = 0;
		for (let j = 0; j < units; j++) s += sd(col(Z, j));
		return s / units;
	});
	return { gradient, spread };
}

export interface UnitStats {
	z: number[];
	mean: number;
	/** Biased variance, as batch norm divides by. */
	variance: number;
	/** √(σ² + ε) */
	std: number;
	xhat: number[];
	/** Batch-norm running statistics of this unit (null for the net without batch norm). */
	running: { mean: number; variance: number } | null;
}

/** One unit's z on the first batch, its batch statistics and the exact standardisation. */
export function unitStats(
	net: DeepNet,
	batchnorm: boolean,
	layer: number,
	unit: number
): UnitStats {
	const z = col(preActivations(net, batchnorm)[layer - 1], unit);
	const mean = z.reduce((s, v) => s + v, 0) / z.length;
	const variance = z.reduce((s, v) => s + (v - mean) ** 2, 0) / z.length;
	const bn = batchnorm ? (net.layers[denseIndex(layer, true) + 1] as BatchNormLayer) : null;
	const std = Math.sqrt(variance + (bn?.eps ?? 1e-5));
	return {
		z,
		mean,
		variance,
		std,
		xhat: z.map((v) => (v - mean) / std),
		running: bn ? { mean: bn.runningMean[unit], variance: bn.runningVar[unit] } : null
	};
}
