import { DIGIT_SIDE, type Digit } from '#lib/data/digits.ts';
import {
	cnnNet,
	createDeepTrainer,
	deepAccuracy,
	type ConvLayer,
	type DeepNet,
	type DeepTrainer
} from '#lib/ml/deep.ts';
import { targetRows } from '#lib/ml/nn.ts';
import { createRng } from '#lib/ml/rng.ts';

/**
 * The module's fixed setup: 1×14×14 → conv 4 (3×3) → ReLU → pool 2 (7×7) → conv 8 (3×3) → ReLU → pool 2 (3×3, the odd
 * border is dropped) → dense 72 → 10, softmax; Adam (0.01), batches of 32 in data order, 20 epochs, start seed 1.
 */
export const EPOCHS = 20;
export const LEARNING_RATE = 0.01;
export const BATCH_SIZE = 32;
export const SEED = 1;
export const N_TRAIN = 480;
export const FILTERS_1 = 4;
export const FILTERS_2 = 8;

/** One 3×3 kernel as three rows. */
export type Kernel = number[][];

export interface DigitData {
	/** Raw pixels 0–16, row by row. */
	pixels: number[][];
	labels: number[];
	train: { X: number[][]; Y: number[][] };
	test: { X: number[][]; Y: number[][] };
	testLabels: number[];
}

/** Train = the first 480 digits, test = the last 120; pixels are scaled to 0–1. */
export function prepareData(digits: readonly Pick<Digit, 'pixels' | 'label'>[]): DigitData {
	const pixels = digits.map((d) => d.pixels);
	const labels = digits.map((d) => d.label);
	const X = pixels.map((p) => p.map((v) => v / 16));
	const Y = targetRows('softmax', labels, 10);
	return {
		pixels,
		labels,
		train: { X: X.slice(0, N_TRAIN), Y: Y.slice(0, N_TRAIN) },
		test: { X: X.slice(N_TRAIN), Y: Y.slice(N_TRAIN) },
		testLabels: labels.slice(N_TRAIN)
	};
}

export const startNet = (): DeepNet =>
	cnnNet(
		{
			input: [1, DIGIT_SIDE, DIGIT_SIDE],
			blocks: [
				{ filters: FILTERS_1, k: 3, pool: 2 },
				{ filters: FILTERS_2, k: 3, pool: 2 }
			],
			outputs: 10,
			loss: 'softmax'
		},
		createRng(SEED)
	);

/** The first conv layer of a net. */
export const firstConv = (net: DeepNet) => net.layers[0] as ConvLayer;
export const secondConv = (net: DeepNet) => net.layers[3] as ConvLayer;

/** `net` with the first layer's kernels replaced by `kernels` (4 × 9 numbers) and its biases set to 0. */
export function withKernels(net: DeepNet, kernels: readonly (readonly number[])[]): DeepNet {
	const first = firstConv(net);
	const layers = net.layers.slice();
	layers[0] = { ...first, K: kernels.flat(), b: first.b.map(() => 0) };
	return { ...net, layers };
}

/** The four edge kernels: vertical, horizontal, diagonal, anti-diagonal. */
export const EDGE_KERNELS: number[][] = [
	[-1, 0, 1, -1, 0, 1, -1, 0, 1],
	[-1, -1, -1, 0, 0, 0, 1, 1, 1],
	[0, 1, 1, -1, 0, 1, -1, -1, 0],
	[1, 1, 0, 1, 0, -1, 0, -1, -1]
];

export const toKernel = (flat: readonly number[]): Kernel => [
	flat.slice(0, 3),
	flat.slice(3, 6),
	flat.slice(6, 9)
];

/** One run: frozen first layer set to `kernels`, or `null` to learn everything. */
export function createRun(
	data: DigitData,
	kernels: readonly (readonly number[])[] | null
): DeepTrainer {
	const start = kernels ? withKernels(startNet(), kernels) : startNet();
	return createDeepTrainer(start, data.train, data.test, {
		optimizer: { kind: 'adam', learningRate: LEARNING_RATE },
		batchSize: BATCH_SIZE,
		frozen: kernels ? [0] : undefined
	});
}

export interface EpochPoint {
	epoch: number;
	trainLoss: number;
	testLoss: number;
	testAcc: number;
}
export const epochPoint = (
	data: DigitData,
	trainer: DeepTrainer,
	p: { net: DeepNet; train: number; val: number }
): EpochPoint => ({
	epoch: trainer.epoch,
	trainLoss: p.train,
	testLoss: p.val,
	testAcc: deepAccuracy(p.net, data.test.X, data.testLabels)
});
