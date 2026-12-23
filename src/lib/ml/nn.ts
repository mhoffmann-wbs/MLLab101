import { argmax, sigmoid } from './metrics.ts';
import { initOptimizerState, optimizerStep, type OptimizerConfig } from './optimizers.ts';
import { createRng, type Rng } from './rng.ts';
import type { ModelSpec } from './types.ts';

/**
 * A small multi-layer perceptron that mirrors scikit-learn's `MLPClassifier`/`MLPRegressor`:
 * same layout of weights, same loss, same backpropagation, same optimisers. Every weight is a
 * plain number, so a module can let you edit any of them by hand.
 *
 * Layer l maps a[l] (length fanIn) to a[l+1] (length fanOut):
 *   z[l] = a[l] · W + b,   a[l+1] = f(z[l])
 * with W[i][j] the weight from input unit i to output unit j (sklearn's `coefs_[l]`, shape
 * fanIn × fanOut) and b sklearn's `intercepts_[l]`. Hidden layers use `activation`; the last
 * layer uses `output`.
 */
export type Activation = 'identity' | 'logistic' | 'tanh' | 'relu' | 'step';
/** logistic: one unit, binary classes · softmax: one unit per class · identity: regression. */
export type OutputActivation = 'logistic' | 'softmax' | 'identity';

export interface Layer {
	W: number[][];
	b: number[];
}

export interface Mlp {
	layers: Layer[];
	activation: Activation;
	output: OutputActivation;
}

/** sklearn clips probabilities to [ε, 1 − ε] before taking logs. */
const EPS = 2.220446049250313e-16;

export function activate(kind: Activation, z: number): number {
	switch (kind) {
		case 'identity':
			return z;
		case 'logistic':
			return sigmoid(z);
		case 'tanh':
			return Math.tanh(z);
		case 'relu':
			return z > 0 ? z : 0;
		case 'step':
			return z > 0 ? 1 : 0;
	}
}

/**
 * f′(z) written in terms of the output a = f(z), as sklearn does. The step function has
 * derivative 0 everywhere it is defined, so a step network cannot be trained by backprop.
 */
export function activationDerivative(kind: Activation, a: number): number {
	switch (kind) {
		case 'identity':
			return 1;
		case 'logistic':
			return a * (1 - a);
		case 'tanh':
			return 1 - a * a;
		case 'relu':
			return a > 0 ? 1 : 0;
		case 'step':
			return 0;
	}
}

export function softmax(z: readonly number[]): number[] {
	const max = Math.max(...z);
	const e = z.map((v) => Math.exp(v - max));
	const s = e.reduce((a, b) => a + b, 0);
	return e.map((v) => v / s);
}

function outputActivate(kind: OutputActivation, z: number[]): number[] {
	if (kind === 'softmax') return softmax(z);
	if (kind === 'logistic') return z.map(sigmoid);
	return z;
}

/** Layer sizes, input first: [2, 3, 1] is two inputs, three hidden units, one output. */
export function layerSizes(net: Mlp): number[] {
	return [net.layers[0].W.length, ...net.layers.map((l) => l.b.length)];
}

/**
 * Glorot-uniform initial weights, as sklearn draws them: W and b uniform on ±√(k / (fanIn +
 * fanOut)) with k = 2 for logistic hidden units and 6 otherwise. (The numbers differ from
 * sklearn's because the random generator does.)
 */
export function initMlp(
	sizes: readonly number[],
	activation: Activation,
	output: OutputActivation,
	rng: Rng
): Mlp {
	const factor = activation === 'logistic' ? 2 : 6;
	const layers: Layer[] = [];
	for (let l = 0; l + 1 < sizes.length; l++) {
		const [fanIn, fanOut] = [sizes[l], sizes[l + 1]];
		const bound = Math.sqrt(factor / (fanIn + fanOut));
		const u = () => (2 * rng.next() - 1) * bound;
		const W = Array.from({ length: fanIn }, () => Array.from({ length: fanOut }, u));
		layers.push({ W, b: Array.from({ length: fanOut }, u) });
	}
	return { layers, activation, output };
}

export function cloneMlp(net: Mlp): Mlp {
	return {
		...net,
		layers: net.layers.map((l) => ({ W: l.W.map((r) => r.slice()), b: l.b.slice() }))
	};
}

/** Every intermediate value of one forward pass: a[0] is the input, a[L] the output. */
export interface ForwardPass {
	/** Pre-activations z[l], one array per layer. */
	z: number[][];
	/** Activations a[0] … a[L]. */
	a: number[][];
}

export function forward(net: Mlp, x: ArrayLike<number>): ForwardPass {
	const a: number[][] = [Array.from(x)];
	const z: number[][] = [];
	const last = net.layers.length - 1;
	net.layers.forEach((L, l) => {
		const prev = a[l];
		const out = L.b.slice();
		for (let i = 0; i < prev.length; i++) {
			const ai = prev[i];
			if (ai === 0) continue;
			const Wi = L.W[i];
			for (let j = 0; j < out.length; j++) out[j] += ai * Wi[j];
		}
		z.push(out);
		a.push(
			l === last ? outputActivate(net.output, out) : out.map((v) => activate(net.activation, v))
		);
	});
	return { z, a };
}

/** The output layer: [P(class 1)] (logistic), class probabilities (softmax) or the prediction. */
export function predictOutput(net: Mlp, x: ArrayLike<number>): number[] {
	const { a } = forward(net, x);
	return a[a.length - 1];
}

/** Class label as sklearn predicts it: P(1) > 0.5 for one logistic unit, else the argmax. */
export function predictClass(net: Mlp, x: ArrayLike<number>): number {
	const out = predictOutput(net, x);
	if (net.output === 'logistic' && out.length === 1) return out[0] > 0.5 ? 1 : 0;
	return argmax(out);
}

export function mlpAccuracy(net: Mlp, X: ArrayLike<number>[], labels: ArrayLike<number>): number {
	let ok = 0;
	for (let i = 0; i < X.length; i++) if (predictClass(net, X[i]) === labels[i]) ok++;
	return X.length ? ok / X.length : 0;
}

/**
 * Targets in the shape of the output layer, as sklearn's label binarizer makes them: [y] for
 * one logistic unit (labels 0/1) or regression, one-hot rows for softmax.
 */
export function targetRows(
	output: OutputActivation,
	y: ArrayLike<number>,
	nClasses?: number
): number[][] {
	const ys = Array.from(y);
	if (output !== 'softmax') return ys.map((v) => [v]);
	const k = nClasses ?? Math.max(...ys) + 1;
	return ys.map((v) => Array.from({ length: k }, (_, j) => (j === v ? 1 : 0)));
}

/**
 * Loss of one output row against its target, before averaging (sklearn's loss functions).
 * For regression with k > 1 outputs sklearn averages the squared error over the outputs but
 * still uses δ = p − t, so its gradient is k times the loss's; with one output they agree.
 */
export function sampleLoss(output: OutputActivation, p: readonly number[], t: readonly number[]) {
	let s = 0;
	for (let k = 0; k < p.length; k++) {
		if (output === 'identity') {
			s += (t[k] - p[k]) ** 2 / (2 * p.length);
			continue;
		}
		const q = Math.min(Math.max(p[k], EPS), 1 - EPS);
		if (t[k] !== 0) s -= t[k] * Math.log(q);
		if (output === 'logistic' && t[k] !== 1) s -= (1 - t[k]) * Math.log(1 - q);
	}
	return s;
}

function sumSquaredWeights(net: Mlp): number {
	let s = 0;
	for (const L of net.layers) for (const row of L.W) for (const w of row) s += w * w;
	return s;
}

/**
 * sklearn's training objective: the mean sample loss (log loss for classifiers, half the mean
 * squared error for regression) plus the L2 penalty ½·α·Σ W² / n. Biases are not penalised.
 */
export function mlpLoss(
	net: Mlp,
	X: ArrayLike<number>[],
	Y: readonly (readonly number[])[],
	alpha = 0
): number {
	let s = 0;
	for (let i = 0; i < X.length; i++) s += sampleLoss(net.output, predictOutput(net, X[i]), Y[i]);
	return s / X.length + (0.5 * alpha * sumSquaredWeights(net)) / X.length;
}

/** One forward and one backward pass for a single sample, every number kept. */
export interface Backprop extends ForwardPass {
	/** δ[l] = ∂loss/∂z[l]; at the output δ = a[L] − t (sigmoid/softmax/identity with their loss). */
	delta: number[][];
	/** ∂loss/∂W and ∂loss/∂b of this sample alone (no penalty). */
	grads: Layer[];
	loss: number;
}

export function backprop(net: Mlp, x: ArrayLike<number>, t: readonly number[]): Backprop {
	const fp = forward(net, x);
	const L = net.layers.length;
	const delta: number[][] = new Array(L);
	const out = fp.a[L];
	delta[L - 1] = out.map((v, k) => v - t[k]);
	for (let l = L - 1; l > 0; l--) {
		const W = net.layers[l].W;
		const a = fp.a[l];
		delta[l - 1] = a.map((ai, i) => {
			let s = 0;
			for (let j = 0; j < delta[l].length; j++) s += W[i][j] * delta[l][j];
			return s * activationDerivative(net.activation, ai);
		});
	}
	const grads = net.layers.map((_, l) => ({
		W: fp.a[l].map((ai) => delta[l].map((d) => ai * d)),
		b: delta[l].slice()
	}));
	return { ...fp, delta, grads, loss: sampleLoss(net.output, out, t) };
}

/** Loss and its gradient over a batch: mean of the sample gradients plus α·W / n. */
export function mlpGradient(
	net: Mlp,
	X: ArrayLike<number>[],
	Y: readonly (readonly number[])[],
	alpha = 0
): { loss: number; grads: Layer[] } {
	const n = X.length;
	const grads: Layer[] = net.layers.map((l) => ({
		W: l.W.map((r) => r.map((w) => alpha * w)),
		b: l.b.map(() => 0)
	}));
	let loss = 0;
	for (let i = 0; i < n; i++) {
		const bp = backprop(net, X[i], Y[i]);
		loss += bp.loss;
		bp.grads.forEach((g, l) => {
			const G = grads[l];
			for (let r = 0; r < g.W.length; r++)
				for (let c = 0; c < g.W[r].length; c++) G.W[r][c] += g.W[r][c];
			for (let c = 0; c < g.b.length; c++) G.b[c] += g.b[c];
		});
	}
	for (const G of grads) {
		for (const row of G.W) for (let c = 0; c < row.length; c++) row[c] /= n;
		for (let c = 0; c < G.b.length; c++) G.b[c] /= n;
	}
	return { loss: loss / n + (0.5 * alpha * sumSquaredWeights(net)) / n, grads };
}

/** All weights, then all biases, layer by layer: the vector the optimisers work on. */
export function flattenLayers(layers: readonly Layer[]): number[] {
	const out: number[] = [];
	for (const L of layers) for (const row of L.W) out.push(...row);
	for (const L of layers) out.push(...L.b);
	return out;
}

/** Inverse of `flattenLayers`, with the shapes of `net`. */
export function withParams(net: Mlp, v: readonly number[]): Mlp {
	let k = 0;
	const layers = net.layers.map((L) => ({
		W: L.W.map((row) => row.map(() => v[k++])),
		b: L.b
	}));
	for (const L of layers) L.b = L.b.map(() => v[k++]);
	return { ...net, layers };
}

export interface TrainOptions {
	optimizer: OptimizerConfig;
	epochs: number;
	/** L2 penalty α (sklearn's `alpha`, default 0 here). */
	alpha?: number;
	/** Samples per update; default all (full batch). */
	batchSize?: number;
	/** Shuffle before every epoch (needs `rng`); otherwise batches follow the data order. */
	shuffle?: boolean;
	rng?: Rng;
}

export interface TrainStep {
	net: Mlp;
	/** Full-data loss of `net` (with penalty). */
	loss: number;
}

/** A training run that can be advanced one epoch at a time (e.g. one per animation frame). */
export interface Trainer {
	readonly net: Mlp;
	readonly epoch: number;
	/** One pass over the data, one optimiser step per batch; returns the new network. */
	step(): Mlp;
}

/**
 * Train as sklearn's `MLPClassifier(solver='sgd' | 'adam')` does: per epoch, cut the data into
 * batches of `batchSize` (in order, or shuffled), and make one optimiser step per batch. The
 * optimiser state (velocity, Adam moments) carries over between epochs.
 */
export function createTrainer(
	start: Mlp,
	X: ArrayLike<number>[],
	Y: readonly (readonly number[])[],
	opts: Omit<TrainOptions, 'epochs'>
): Trainer {
	const { optimizer, alpha = 0, rng } = opts;
	const n = X.length;
	const batch = Math.min(opts.batchSize ?? n, n);
	const shuffle = (opts.shuffle ?? false) && rng !== undefined;
	let net = cloneMlp(start);
	let params = flattenLayers(net.layers);
	let state = initOptimizerState(params.length);
	let epoch = 0;
	const order = Array.from({ length: n }, (_, i) => i);
	return {
		get net() {
			return net;
		},
		get epoch() {
			return epoch;
		},
		step() {
			if (shuffle) {
				for (let i = n - 1; i > 0; i--) {
					const j = Math.floor(rng.next() * (i + 1));
					[order[i], order[j]] = [order[j], order[i]];
				}
			}
			for (let s = 0; s < n; s += batch) {
				const idx = order.slice(s, s + batch);
				const { grads } = mlpGradient(
					net,
					idx.map((i) => X[i]),
					idx.map((i) => Y[i]),
					alpha
				);
				({ params, state } = optimizerStep(optimizer, state, params, flattenLayers(grads)));
				net = withParams(net, params);
			}
			epoch++;
			return net;
		}
	};
}

/**
 * All epochs of `createTrainer` at once: the network before the first epoch and after each one.
 * With a full batch and no shuffling, step k's loss equals sklearn's `loss_curve_[k]`.
 */
export function trainPath(
	start: Mlp,
	X: ArrayLike<number>[],
	Y: readonly (readonly number[])[],
	opts: TrainOptions
): TrainStep[] {
	const alpha = opts.alpha ?? 0;
	const trainer = createTrainer(start, X, Y, opts);
	const path: TrainStep[] = [{ net: trainer.net, loss: mlpLoss(trainer.net, X, Y, alpha) }];
	for (let e = 0; e < opts.epochs; e++) {
		const net = trainer.step();
		path.push({ net, loss: mlpLoss(net, X, Y, alpha) });
	}
	return path;
}

export interface MlpData {
	X: ArrayLike<number>[];
	Y: number[][];
	alpha?: number;
}

/**
 * A ModelSpec for one architecture: `fit` trains from a seeded Glorot start, `path` from any
 * start (yours) with the given optimiser.
 */
export function mlpSpec(
	sizes: readonly number[],
	activation: Activation,
	output: OutputActivation,
	{ seed, train }: { seed: number; train: TrainOptions }
): ModelSpec<Mlp, MlpData, Partial<TrainOptions>> {
	const pathFrom = (d: MlpData, start: Mlp, o?: Partial<TrainOptions>) =>
		trainPath(start, d.X, d.Y, { ...train, alpha: d.alpha ?? train.alpha, ...o }).map((s) => s.net);
	return {
		loss: (net, d) => mlpLoss(net, d.X, d.Y, d.alpha ?? train.alpha),
		fit: (d) => pathFrom(d, initMlp(sizes, activation, output, createRng(seed))).at(-1)!,
		path: pathFrom
	};
}
