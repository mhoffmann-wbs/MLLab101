import { DIGIT_PIXELS, type Digit } from '#lib/data/digits.ts';
import {
	createDeepTrainer,
	deepGradient,
	denseNet,
	forwardBatch,
	predictDeep,
	type DeepNet,
	type DeepTrainer
} from '#lib/ml/deep.ts';
import { createRng } from '#lib/ml/rng.ts';
import { fitPca, pcaReconstruct, reconstructionMse, type PcaModel } from '#lib/ml/pca.ts';

/**
 * The module's fixed setup: 196 → 32 → 2 (the code) → 32 → 196, ReLU in the two hidden layers, linear
 * code and output, MSE over all 196 pixels. Adam (0.003), batches of 32 in data order, 150 epochs.
 * The encoder's start is seed 1, the decoder's seed 2.
 */
export const EPOCHS = 150;
export const LEARNING_RATE = 0.003;
export const BATCH_SIZE = 32;
export const N_TRAIN = 480;
export const HIDDEN = 32;
/** The map is redrawn every this many epochs when training is replayed. */
export const SNAP_EVERY = 5;
/** "Find the best code": gradient descent on the code, this many steps of this size. */
export const BEST_STEPS = 200;
export const BEST_STEP_SIZE = 2;

export type Code = [number, number];

export interface AeData {
	pixels: number[][];
	labels: number[];
	train: number[][];
	test: number[][];
	testLabels: number[];
}

/** Train = the first 480 digits, test = the last 120; pixels are scaled to 0–1. */
export function prepareData(digits: readonly Pick<Digit, 'pixels' | 'label'>[]): AeData {
	const pixels = digits.map((d) => d.pixels);
	const labels = digits.map((d) => d.label);
	const X = pixels.map((p) => p.map((v) => v / 16));
	return {
		pixels,
		labels,
		train: X.slice(0, N_TRAIN),
		test: X.slice(N_TRAIN),
		testLabels: labels.slice(N_TRAIN)
	};
}

/** Layers 0–2 are the encoder, 3–5 the decoder. */
export function startNet(): DeepNet {
	const enc = denseNet([DIGIT_PIXELS, HIDDEN, 2], { loss: 'mse' }, createRng(1));
	const dec = denseNet([2, HIDDEN, DIGIT_PIXELS], { loss: 'mse' }, createRng(2));
	return { loss: 'mse', layers: [...enc.layers, ...dec.layers] };
}

export function createRun(data: AeData): DeepTrainer {
	return createDeepTrainer(
		startNet(),
		{ X: data.train, Y: data.train },
		{ X: data.test, Y: data.test },
		{ optimizer: { kind: 'adam', learningRate: LEARNING_RATE }, batchSize: BATCH_SIZE }
	);
}

/** The codes (2 numbers) the encoder gives the rows. */
export const encode = (net: DeepNet, X: number[][]): Code[] =>
	forwardBatch(net, X).acts[3] as Code[];

/** The decoder alone, as a net whose input is a code. */
export const decoderOf = (net: DeepNet): DeepNet => ({ loss: 'mse', layers: net.layers.slice(3) });

export const decode = (net: DeepNet, z: readonly number[]): number[] =>
	predictDeep(decoderOf(net), [z as number[]])[0];

/** Mean squared error over the 196 pixels of one digit. */
export const mseRow = (x: readonly number[], xhat: readonly number[]): number =>
	x.reduce((s, v, j) => s + (v - xhat[j]) ** 2, 0) / x.length;

/** Reconstruction error of one digit rebuilt from the code `z`. */
export const errorAt = (net: DeepNet, x: readonly number[], z: readonly number[]): number =>
	mseRow(x, decode(net, z));

/**
 * Gradient descent on the code: z ← z − 2·∂MSE/∂z, from `start`, with the decoder fixed.
 * Returns every state, `BEST_STEPS + 1` of them.
 */
export function bestCodePath(net: DeepNet, x: readonly number[], start: Code): Code[] {
	const dec = decoderOf(net);
	const path: Code[] = [start];
	let z: Code = start;
	for (let s = 0; s < BEST_STEPS; s++) {
		const g = deepGradient(dec, [z], [x as number[]]).inputGrad[0];
		z = [z[0] - BEST_STEP_SIZE * g[0], z[1] - BEST_STEP_SIZE * g[1]];
		path.push(z);
	}
	return path;
}

export interface Reference {
	pca: PcaModel;
	pcaTest: number;
	meanTest: number;
	pcaPerClass: number[];
}

const mean = (v: number[]) => v.reduce((s, a) => s + a, 0) / v.length;

/** Error of each digit class (0–9) when a reconstruction `R` of the test digits is given. */
export function perClass(data: AeData, R: number[][]): number[] {
	return Array.from({ length: 10 }, (_, c) =>
		mean(data.test.flatMap((x, i) => (data.testLabels[i] === c ? [mseRow(x, R[i])] : [])))
	);
}

/** 2-component PCA fitted on the training digits, and the "predict the mean digit" baseline. */
export function reference(data: AeData): Reference {
	const pca = fitPca(data.train);
	const mu = pca.mean;
	return {
		pca,
		pcaTest: reconstructionMse(pca, data.test, 2),
		meanTest: mean(data.test.map((x) => mseRow(x, mu))),
		pcaPerClass: perClass(data, pcaReconstruct(pca, data.test, 2))
	};
}

/** The reconstructions of the test digits by a net. */
export const reconstruct = (net: DeepNet, X: number[][]): number[][] => predictDeep(net, X);
