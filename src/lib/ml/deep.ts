import { initMlp } from './nn.ts';
import {
	initOptimizerState,
	optimizerStep,
	type OptimizerConfig,
	type OptimizerState
} from './optimizers.ts';
import type { Rng } from './rng.ts';

/**
 * A sequential network for the deep-learning chapter, built from layers as PyTorch and Keras
 * build it, and run on a whole batch at a time (dropout and batch normalisation need the batch).
 * `nn.ts` mirrors scikit-learn's MLP and stays the engine of chapter 7; this one follows PyTorch:
 *
 * - dense:     Z = X·W + b, with W[i][j] from input i to output j (Keras' kernel; PyTorch stores Wᵀ)
 * - act:       ReLU, tanh, sigmoid or identity, element-wise
 * - dropout:   in training, each unit is zeroed with probability p and the rest are scaled by
 *              1 / (1 − p) (inverted dropout, `nn.Dropout`); in evaluation it does nothing
 * - batchnorm: in training, each unit is standardised with the batch's mean and (biased) variance,
 *              then scaled by γ and shifted by β; running averages of mean and (unbiased) variance
 *              are kept with momentum 0.1 and used in evaluation (`nn.BatchNorm1d`)
 * - embedding: one row of E per category: input rows hold one category index each
 *
 * The last layer outputs logits; the loss applies the output function: binary cross-entropy on one
 * logit (`BCEWithLogitsLoss`), softmax cross-entropy on k logits (`CrossEntropyLoss`) or the mean
 * squared error over all outputs (`MSELoss`). All are means over the batch. Weight decay adds
 * ½·λ·ΣW² over the dense kernels (not biases, γ, β or embeddings) to the loss.
 */
export type ActFn = 'relu' | 'tanh' | 'sigmoid' | 'identity';
export type LossKind = 'bce' | 'softmax' | 'mse';

export interface DenseLayer {
	kind: 'dense';
	W: number[][];
	b: number[];
}
export interface ActLayer {
	kind: 'act';
	fn: ActFn;
}
export interface DropoutLayer {
	kind: 'dropout';
	p: number;
}
export interface BatchNormLayer {
	kind: 'batchnorm';
	gamma: number[];
	beta: number[];
	runningMean: number[];
	runningVar: number[];
	momentum: number;
	eps: number;
}
export interface EmbeddingLayer {
	kind: 'embedding';
	E: number[][];
}
/**
 * 2-D convolution (cross-correlation, as in every CNN library), stride 1. Rows hold images flattened
 * channel by channel, then row by row (PyTorch's C×H×W). K is flat in PyTorch's weight order
 * [out][in][k][k]; padding 'same' pads (k − 1) / 2 zeros on every side (odd k only).
 */
export interface ConvLayer {
	kind: 'conv';
	inShape: [channels: number, height: number, width: number];
	filters: number;
	k: number;
	padding: 'valid' | 'same';
	K: number[];
	b: number[];
}
/** Non-overlapping size×size max pooling per channel; a leftover border is dropped (PyTorch floors). */
export interface PoolLayer {
	kind: 'maxpool';
	inShape: [channels: number, height: number, width: number];
	size: number;
}
export type DeepLayer =
	DenseLayer | ActLayer | DropoutLayer | BatchNormLayer | EmbeddingLayer | ConvLayer | PoolLayer;

/** Output shape C×H×W of a conv or pooling layer. */
export function outShape(layer: ConvLayer | PoolLayer): [number, number, number] {
	const [c, h, w] = layer.inShape;
	if (layer.kind === 'maxpool') return [c, Math.floor(h / layer.size), Math.floor(w / layer.size)];
	const shrink = layer.padding === 'same' ? 0 : layer.k - 1;
	return [layer.filters, h - shrink, w - shrink];
}

export interface DeepNet {
	layers: DeepLayer[];
	loss: LossKind;
}

type Matrix = number[][];

// --- building nets ---

export interface DenseNetOptions {
	/** Hidden activation (default relu). */
	act?: ActFn;
	/** Dropout rate after every hidden activation (0 or absent: no dropout layer). */
	dropout?: number;
	/** Batch norm between every hidden dense layer and its activation. */
	batchnorm?: boolean;
	loss: LossKind;
}

export function batchNormLayer(units: number, momentum = 0.1, eps = 1e-5): BatchNormLayer {
	return {
		kind: 'batchnorm',
		gamma: new Array(units).fill(1),
		beta: new Array(units).fill(0),
		runningMean: new Array(units).fill(0),
		runningVar: new Array(units).fill(1),
		momentum,
		eps
	};
}

/**
 * Dense → (batchnorm) → act → (dropout) per hidden layer, then a dense output layer. The weights
 * are `initMlp`'s Glorot-uniform draws in the same order, so a Python snippet that copies the
 * app's start (mulberry32 + Glorot) works for both engines.
 */
export function denseNet(sizes: readonly number[], opts: DenseNetOptions, rng: Rng): DeepNet {
	const act = opts.act ?? 'relu';
	const mlp = initMlp(sizes, act === 'sigmoid' ? 'logistic' : act, 'identity', rng);
	const layers: DeepLayer[] = [];
	mlp.layers.forEach(({ W, b }, l) => {
		layers.push({ kind: 'dense', W, b });
		if (l === mlp.layers.length - 1) return;
		if (opts.batchnorm) layers.push(batchNormLayer(b.length));
		layers.push({ kind: 'act', fn: act });
		if (opts.dropout) layers.push({ kind: 'dropout', p: opts.dropout });
	});
	return { layers, loss: opts.loss };
}

// --- forward ---

const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z)));

export interface ForwardOptions {
	/** Training mode: dropout active, batch norm on batch statistics (default false). */
	train?: boolean;
	/** Dropout masks per dropout layer (in layer order), 1 = keep, 0 = drop; else drawn from `rng`. */
	masks?: Matrix[];
	rng?: Rng;
}

/** What the backward pass needs from each layer. */
type Cache =
	| { kind: 'dense'; X: Matrix }
	| { kind: 'act'; A: Matrix }
	| { kind: 'dropout'; scale: Matrix | null }
	| { kind: 'batchnorm'; xhat: Matrix; invStd: number[] }
	| { kind: 'embedding'; idx: number[] }
	| { kind: 'conv'; X: Matrix }
	| { kind: 'maxpool'; argmax: Int32Array[] };

export interface DeepForward {
	/** Logits of the last layer. */
	out: Matrix;
	/** Output of every layer, input first: acts[0] = X, acts[l + 1] = output of layer l. */
	acts: Matrix[];
	/** Dropout masks used (1 keep / 0 drop), one per dropout layer, in layer order. */
	masks: Matrix[];
	/** The net with updated batch-norm running statistics (training mode), else the same net. */
	net: DeepNet;
	cache: Cache[];
}

const ACT: Record<ActFn, (z: number) => number> = {
	relu: (z) => (z > 0 ? z : 0),
	tanh: Math.tanh,
	sigmoid,
	identity: (z) => z
};
const ACT_GRAD: Record<ActFn, (a: number) => number> = {
	relu: (a) => (a > 0 ? 1 : 0),
	tanh: (a) => 1 - a * a,
	sigmoid: (a) => a * (1 - a),
	identity: () => 1
};
const actFn = (fn: ActFn) => ACT[fn];
const actGradFn = (fn: ActFn) => ACT_GRAD[fn];

/** f applied to every entry, with plain loops (the hot path of every layer). */
function mapRows(M: Matrix, f: (v: number) => number): Matrix {
	const out: Matrix = new Array(M.length);
	for (let r = 0; r < M.length; r++) {
		const row = M[r];
		const o = new Array<number>(row.length);
		for (let j = 0; j < row.length; j++) o[j] = f(row[j]);
		out[r] = o;
	}
	return out;
}

/** Entry-wise product. */
function mulRows(A: Matrix, B: Matrix): Matrix {
	const out: Matrix = new Array(A.length);
	for (let r = 0; r < A.length; r++) {
		const a = A[r];
		const b = B[r];
		const o = new Array<number>(a.length);
		for (let j = 0; j < a.length; j++) o[j] = a[j] * b[j];
		out[r] = o;
	}
	return out;
}

/** X·W + b, row by row; reads W row-wise and skips zero inputs (ReLU and dropout leave many). */
function denseForward(X: Matrix, W: Matrix, b: readonly number[]): Matrix {
	const out: Matrix = new Array(X.length);
	const m = b.length;
	for (let r = 0; r < X.length; r++) {
		const x = X[r];
		const z = b.slice();
		for (let i = 0; i < x.length; i++) {
			const xi = x[i];
			if (xi === 0) continue;
			const w = W[i];
			for (let j = 0; j < m; j++) z[j] += xi * w[j];
		}
		out[r] = z;
	}
	return out;
}

/** dW = Xᵀ·G + λ·W and db = column sums of G. */
function denseWeightGrad(X: Matrix, G: Matrix, W: Matrix, wd: number): { W: Matrix; b: number[] } {
	const m = W[0]?.length ?? 0;
	const dW: Matrix = W.map((row) => (wd ? row.map((w) => wd * w) : new Array(m).fill(0)));
	const db = new Array<number>(m).fill(0);
	for (let r = 0; r < X.length; r++) {
		const x = X[r];
		const g = G[r];
		for (let j = 0; j < m; j++) db[j] += g[j];
		for (let i = 0; i < x.length; i++) {
			const xi = x[i];
			if (xi === 0) continue;
			const d = dW[i];
			for (let j = 0; j < m; j++) d[j] += xi * g[j];
		}
	}
	return { W: dW, b: db };
}

/** dX = G·Wᵀ. */
function denseInputGrad(G: Matrix, W: Matrix): Matrix {
	const out: Matrix = new Array(G.length);
	const m = W[0]?.length ?? 0;
	for (let r = 0; r < G.length; r++) {
		const g = G[r];
		const dx = new Array<number>(W.length);
		for (let i = 0; i < W.length; i++) {
			const w = W[i];
			let s = 0;
			for (let j = 0; j < m; j++) s += w[j] * g[j];
			dx[i] = s;
		}
		out[r] = dx;
	}
	return out;
}

/**
 * One image through a conv layer. Loops run kernel tap by kernel tap, with the innermost loop along
 * a contiguous output row, and the valid output range for each tap computed once instead of
 * checking the border at every pixel.
 */
function convForward(layer: ConvLayer, x: readonly number[]): number[] {
	const [C, H, W] = layer.inShape;
	const { k, filters, K, b } = layer;
	const pad = layer.padding === 'same' ? (k - 1) / 2 : 0;
	const [, Ho, Wo] = outShape(layer);
	const out = new Array<number>(filters * Ho * Wo);
	for (let o = 0; o < filters; o++) {
		const oBase = o * Ho * Wo;
		for (let i = 0; i < Ho * Wo; i++) out[oBase + i] = b[o];
		for (let c = 0; c < C; c++) {
			const xBase = c * H * W;
			for (let u = 0; u < k; u++) {
				const y0 = Math.max(0, pad - u);
				const y1 = Math.min(Ho, H + pad - u);
				for (let v = 0; v < k; v++) {
					const w = K[((o * C + c) * k + u) * k + v];
					if (w === 0) continue;
					const x0 = Math.max(0, pad - v);
					const x1 = Math.min(Wo, W + pad - v);
					for (let y = y0; y < y1; y++) {
						const outRow = oBase + y * Wo;
						const inRow = xBase + (y + u - pad) * W + v - pad;
						for (let xo = x0; xo < x1; xo++) out[outRow + xo] += w * x[inRow + xo];
					}
				}
			}
		}
	}
	return out;
}

/**
 * Adds this image's kernel and bias gradients to dK, db; returns the gradient for the input. Same
 * loop order as `convForward`.
 */
function convBackward(
	layer: ConvLayer,
	x: readonly number[],
	g: readonly number[],
	dK: number[],
	db: number[]
): number[] {
	const [C, H, W] = layer.inShape;
	const { k, filters, K } = layer;
	const pad = layer.padding === 'same' ? (k - 1) / 2 : 0;
	const [, Ho, Wo] = outShape(layer);
	const dx = new Array<number>(C * H * W).fill(0);
	for (let o = 0; o < filters; o++) {
		const oBase = o * Ho * Wo;
		let sb = 0;
		for (let i = 0; i < Ho * Wo; i++) sb += g[oBase + i];
		db[o] += sb;
		for (let c = 0; c < C; c++) {
			const xBase = c * H * W;
			for (let u = 0; u < k; u++) {
				const y0 = Math.max(0, pad - u);
				const y1 = Math.min(Ho, H + pad - u);
				for (let v = 0; v < k; v++) {
					const ki = ((o * C + c) * k + u) * k + v;
					const w = K[ki];
					const x0 = Math.max(0, pad - v);
					const x1 = Math.min(Wo, W + pad - v);
					let sk = 0;
					for (let y = y0; y < y1; y++) {
						const outRow = oBase + y * Wo;
						const inRow = xBase + (y + u - pad) * W + v - pad;
						for (let xo = x0; xo < x1; xo++) {
							const go = g[outRow + xo];
							sk += go * x[inRow + xo];
							dx[inRow + xo] += go * w;
						}
					}
					dK[ki] += sk;
				}
			}
		}
	}
	return dx;
}

/** Max pooling of one image; idx holds, per output, the input position of its maximum (first wins). */
function poolForward(layer: PoolLayer, x: readonly number[]): { out: number[]; idx: Int32Array } {
	const [C, H, W] = layer.inShape;
	const s = layer.size;
	const [, Ho, Wo] = outShape(layer);
	const out = new Array<number>(C * Ho * Wo);
	const idx = new Int32Array(C * Ho * Wo);
	for (let c = 0; c < C; c++) {
		for (let y = 0; y < Ho; y++) {
			for (let xo = 0; xo < Wo; xo++) {
				let best = -Infinity;
				let at = 0;
				for (let u = 0; u < s; u++) {
					for (let v = 0; v < s; v++) {
						const i = c * H * W + (y * s + u) * W + (xo * s + v);
						if (x[i] > best) {
							best = x[i];
							at = i;
						}
					}
				}
				const o = (c * Ho + y) * Wo + xo;
				out[o] = best;
				idx[o] = at;
			}
		}
	}
	return { out, idx };
}

export interface CnnOptions {
	/** Input image C×H×W (rows of the data are images flattened in this order). */
	input: [number, number, number];
	/** Conv blocks: conv (k×k, 'same') → act → max pool (if pool > 1). */
	blocks: { filters: number; k: number; pool: number }[];
	/** Dense hidden layers after flattening. */
	hidden?: number[];
	outputs: number;
	act?: ActFn;
	loss: LossKind;
}

/**
 * A small CNN with Glorot-uniform weights as Keras draws them for conv layers (fan-in = in·k·k,
 * fan-out = filters·k·k; K in weight order, then b with the same bound), and `initMlp`'s draws for
 * the dense part, all from one rng in layer order.
 */
export function cnnNet(opts: CnnOptions, rng: Rng): DeepNet {
	const act = opts.act ?? 'relu';
	const factor = act === 'sigmoid' ? 2 : 6;
	const layers: DeepLayer[] = [];
	let shape: [number, number, number] = opts.input;
	for (const { filters, k, pool } of opts.blocks) {
		const bound = Math.sqrt(factor / ((shape[0] + filters) * k * k));
		const u = () => (2 * rng.next() - 1) * bound;
		const conv: ConvLayer = {
			kind: 'conv',
			inShape: shape,
			filters,
			k,
			padding: 'same',
			K: Array.from({ length: filters * shape[0] * k * k }, u),
			b: Array.from({ length: filters }, u)
		};
		layers.push(conv, { kind: 'act', fn: act });
		shape = outShape(conv);
		if (pool > 1) {
			const p: PoolLayer = { kind: 'maxpool', inShape: shape, size: pool };
			layers.push(p);
			shape = outShape(p);
		}
	}
	const head = denseNet(
		[shape[0] * shape[1] * shape[2], ...(opts.hidden ?? []), opts.outputs],
		{
			act,
			loss: opts.loss
		},
		rng
	);
	return { layers: [...layers, ...head.layers], loss: opts.loss };
}

export function forwardBatch(net: DeepNet, X: Matrix, opts: ForwardOptions = {}): DeepForward {
	const train = opts.train ?? false;
	const acts: Matrix[] = [X];
	const masks: Matrix[] = [];
	const cache: Cache[] = [];
	const layers = net.layers.slice();
	let h = X;
	let d = 0; // dropout layer counter
	net.layers.forEach((layer, l) => {
		if (layer.kind === 'dense') {
			cache.push({ kind: 'dense', X: h });
			h = denseForward(h, layer.W, layer.b);
		} else if (layer.kind === 'act') {
			h = mapRows(h, actFn(layer.fn));
			cache.push({ kind: 'act', A: h });
		} else if (layer.kind === 'dropout') {
			if (!train || layer.p === 0) {
				cache.push({ kind: 'dropout', scale: null });
			} else {
				const keep = 1 / (1 - layer.p);
				const mask =
					opts.masks?.[d] ??
					h.map((row) =>
						row.map(() => {
							if (!opts.rng) throw new Error('dropout in training mode needs masks or an rng');
							return opts.rng.next() < layer.p ? 0 : 1;
						})
					);
				masks.push(mask);
				const scale = mapRows(mask, (m) => m * keep);
				h = mulRows(h, scale);
				cache.push({ kind: 'dropout', scale });
			}
			d++;
		} else if (layer.kind === 'batchnorm') {
			const units = layer.gamma.length;
			let mean = layer.runningMean;
			let variance = layer.runningVar;
			if (train) {
				const n = h.length;
				mean = Array.from({ length: units }, (_, j) => h.reduce((s, r) => s + r[j], 0) / n);
				variance = Array.from(
					{ length: units },
					(_, j) => h.reduce((s, r) => s + (r[j] - mean[j]) ** 2, 0) / n
				);
				const m = layer.momentum;
				const unbiased = n > 1 ? n / (n - 1) : 1;
				layers[l] = {
					...layer,
					runningMean: layer.runningMean.map((r, j) => (1 - m) * r + m * mean[j]),
					runningVar: layer.runningVar.map((r, j) => (1 - m) * r + m * variance[j] * unbiased)
				};
			}
			const invStd = variance.map((v) => 1 / Math.sqrt(v + layer.eps));
			const xhat = h.map((row) => row.map((v, j) => (v - mean[j]) * invStd[j]));
			h = xhat.map((row) => row.map((v, j) => layer.gamma[j] * v + layer.beta[j]));
			cache.push({ kind: 'batchnorm', xhat, invStd });
		} else if (layer.kind === 'conv') {
			cache.push({ kind: 'conv', X: h });
			h = h.map((x) => convForward(layer, x));
		} else if (layer.kind === 'maxpool') {
			const argmax: Int32Array[] = [];
			h = h.map((x) => {
				const { out, idx } = poolForward(layer, x);
				argmax.push(idx);
				return out;
			});
			cache.push({ kind: 'maxpool', argmax });
		} else {
			const idx = h.map((row) => row[0]);
			cache.push({ kind: 'embedding', idx });
			h = idx.map((k) => layer.E[k].slice());
		}
		acts.push(h);
	});
	return { out: h, acts, masks, net: train ? { ...net, layers } : net, cache };
}

/** Evaluation-mode outputs after the output function: P(class 1), class probabilities or values. */
export function predictDeep(net: DeepNet, X: Matrix): Matrix {
	const { out } = forwardBatch(net, X);
	if (net.loss === 'bce') return out.map((r) => [sigmoid(r[0])]);
	if (net.loss === 'softmax') return out.map(softmaxRow);
	return out;
}

function softmaxRow(z: readonly number[]): number[] {
	const m = Math.max(...z);
	const e = z.map((v) => Math.exp(v - m));
	const s = e.reduce((a, b) => a + b, 0);
	return e.map((v) => v / s);
}

// --- loss ---

/** Mean loss of logits against targets (rows: [0/1] for bce, one-hot for softmax, values for mse). */
export function dataLoss(kind: LossKind, out: Matrix, Y: Matrix): number {
	let s = 0;
	if (kind === 'bce') {
		out.forEach(([z], i) => {
			s += Math.max(z, 0) - z * Y[i][0] + Math.log1p(Math.exp(-Math.abs(z)));
		});
		return s / out.length;
	}
	if (kind === 'softmax') {
		out.forEach((z, i) => {
			const m = Math.max(...z);
			const lse = m + Math.log(z.reduce((a, v) => a + Math.exp(v - m), 0));
			z.forEach((v, j) => (s += Y[i][j] * (lse - v)));
		});
		return s / out.length;
	}
	out.forEach((z, i) => z.forEach((v, j) => (s += (v - Y[i][j]) ** 2)));
	return s / (out.length * (out[0]?.length ?? 1));
}

/** ½·λ·ΣW² over the dense kernels. */
export function weightPenalty(net: DeepNet, weightDecay: number): number {
	if (!weightDecay) return 0;
	let s = 0;
	for (const l of net.layers)
		if (l.kind === 'dense') for (const r of l.W) for (const w of r) s += w * w;
	return 0.5 * weightDecay * s;
}

/** Evaluation-mode data loss (no penalty): the number to compare between train and validation. */
export function evalLoss(net: DeepNet, X: Matrix, Y: Matrix): number {
	return dataLoss(net.loss, forwardBatch(net, X).out, Y);
}

export function deepAccuracy(net: DeepNet, X: Matrix, labels: readonly number[]): number {
	const p = predictDeep(net, X);
	let hits = 0;
	p.forEach((row, i) => {
		const cls = net.loss === 'bce' ? (row[0] > 0.5 ? 1 : 0) : row.indexOf(Math.max(...row));
		if (cls === labels[i]) hits++;
	});
	return hits / labels.length;
}

// --- backward ---

/** Gradient of one layer's parameters (null for layers without any). */
export type LayerGrad =
	| { kind: 'dense'; W: Matrix; b: number[] }
	| { kind: 'batchnorm'; gamma: number[]; beta: number[] }
	| { kind: 'embedding'; E: Matrix }
	| { kind: 'conv'; K: number[]; b: number[] }
	| null;

export interface DeepGradient {
	/** Training-mode loss of the batch, with the weight penalty. */
	loss: number;
	grads: LayerGrad[];
	/** The net with updated batch-norm running statistics. */
	net: DeepNet;
	masks: Matrix[];
	/** ∂loss/∂X for every input row (meaningless below an embedding layer). */
	inputGrad: Matrix;
}

export interface GradientOptions extends ForwardOptions {
	weightDecay?: number;
}

/** Training-mode forward and backward pass over one batch. */
export function deepGradient(
	net: DeepNet,
	X: Matrix,
	Y: Matrix,
	opts: GradientOptions = {}
): DeepGradient {
	const wd = opts.weightDecay ?? 0;
	const fwd = forwardBatch(net, X, { train: true, ...opts });
	const n = X.length;
	const k = fwd.out[0]?.length ?? 1;
	// dLoss / dlogits, already divided by the batch size
	let g: Matrix = fwd.out.map((z, i) => {
		if (net.loss === 'bce') return [(sigmoid(z[0]) - Y[i][0]) / n];
		if (net.loss === 'softmax') return softmaxRow(z).map((p, j) => (p - Y[i][j]) / n);
		return z.map((v, j) => (2 * (v - Y[i][j])) / (n * k));
	});
	const grads: LayerGrad[] = new Array(net.layers.length).fill(null);
	for (let l = net.layers.length - 1; l >= 0; l--) {
		const layer = net.layers[l];
		const c = fwd.cache[l];
		if (layer.kind === 'dense' && c.kind === 'dense') {
			grads[l] = { kind: 'dense', ...denseWeightGrad(c.X, g, layer.W, wd) };
			g = denseInputGrad(g, layer.W);
		} else if (layer.kind === 'act' && c.kind === 'act') {
			g = mulRows(g, mapRows(c.A, actGradFn(layer.fn)));
		} else if (layer.kind === 'dropout' && c.kind === 'dropout') {
			if (c.scale) g = mulRows(g, c.scale);
		} else if (layer.kind === 'batchnorm' && c.kind === 'batchnorm') {
			const units = layer.gamma.length;
			const gamma = Array.from({ length: units }, (_, j) =>
				g.reduce((s, row, r) => s + row[j] * c.xhat[r][j], 0)
			);
			const beta = Array.from({ length: units }, (_, j) => g.reduce((s, row) => s + row[j], 0));
			grads[l] = { kind: 'batchnorm', gamma, beta };
			// dx = invStd / n · (n·dx̂ − Σdx̂ − x̂·Σ(dx̂·x̂)), with dx̂ = dy·γ
			g = g.map((row, r) =>
				row.map((v, j) => {
					const dxhat = v * layer.gamma[j];
					const sum = beta[j] * layer.gamma[j];
					const dot = gamma[j] * layer.gamma[j];
					return (c.invStd[j] / n) * (n * dxhat - sum - c.xhat[r][j] * dot);
				})
			);
		} else if (layer.kind === 'conv' && c.kind === 'conv') {
			const K = new Array<number>(layer.K.length).fill(0);
			const b = new Array<number>(layer.filters).fill(0);
			g = g.map((gr, r) => convBackward(layer, c.X[r], gr, K, b));
			grads[l] = { kind: 'conv', K, b };
		} else if (layer.kind === 'maxpool' && c.kind === 'maxpool') {
			const len = layer.inShape[0] * layer.inShape[1] * layer.inShape[2];
			g = g.map((gr, r) => {
				const dx = new Array<number>(len).fill(0);
				const idx = c.argmax[r];
				for (let o = 0; o < gr.length; o++) dx[idx[o]] += gr[o];
				return dx;
			});
		} else if (layer.kind === 'embedding' && c.kind === 'embedding') {
			const E = layer.E.map((row) => row.map(() => 0));
			c.idx.forEach((id, r) => g[r].forEach((v, j) => (E[id][j] += v)));
			grads[l] = { kind: 'embedding', E };
		}
	}
	return {
		loss: dataLoss(net.loss, fwd.out, Y) + weightPenalty(net, wd),
		grads,
		net: fwd.net,
		masks: fwd.masks,
		inputGrad: g
	};
}

// --- parameters as one vector ---

/**
 * Trainable numbers layer by layer: dense W (row by row) then b, batch norm γ then β, embedding E,
 * conv K (PyTorch's weight order) then b.
 */
export function deepParams(net: DeepNet): number[] {
	const v: number[] = [];
	for (const l of net.layers) {
		if (l.kind === 'dense') {
			for (const r of l.W) v.push(...r);
			v.push(...l.b);
		} else if (l.kind === 'batchnorm') v.push(...l.gamma, ...l.beta);
		else if (l.kind === 'embedding') for (const r of l.E) v.push(...r);
		else if (l.kind === 'conv') v.push(...l.K, ...l.b);
	}
	return v;
}

/** A gradient of the same shape, all zeros (a frozen layer). */
function zeroGrad(g: NonNullable<LayerGrad>): LayerGrad {
	const z = (v: readonly number[]) => v.map(() => 0);
	if (g.kind === 'dense') return { kind: 'dense', W: g.W.map(z), b: z(g.b) };
	if (g.kind === 'batchnorm') return { kind: 'batchnorm', gamma: z(g.gamma), beta: z(g.beta) };
	if (g.kind === 'conv') return { kind: 'conv', K: z(g.K), b: z(g.b) };
	return { kind: 'embedding', E: g.E.map(z) };
}

/** The gradients in `deepParams` order. */
export function flattenGrads(grads: readonly LayerGrad[]): number[] {
	const v: number[] = [];
	for (const g of grads) {
		if (!g) continue;
		if (g.kind === 'dense') {
			for (const r of g.W) v.push(...r);
			v.push(...g.b);
		} else if (g.kind === 'batchnorm') v.push(...g.gamma, ...g.beta);
		else if (g.kind === 'conv') v.push(...g.K, ...g.b);
		else for (const r of g.E) v.push(...r);
	}
	return v;
}

/** Inverse of `deepParams`, with the shapes (and running statistics) of `net`. */
export function withDeepParams(net: DeepNet, v: readonly number[]): DeepNet {
	let k = 0;
	const take = (n: number) => v.slice(k, (k += n));
	const layers = net.layers.map((l): DeepLayer => {
		if (l.kind === 'dense') {
			const W = l.W.map((r) => take(r.length));
			return { ...l, W, b: take(l.b.length) };
		}
		if (l.kind === 'batchnorm') {
			const gamma = take(l.gamma.length);
			return { ...l, gamma, beta: take(l.beta.length) };
		}
		if (l.kind === 'embedding') return { ...l, E: l.E.map((r) => take(r.length)) };
		if (l.kind === 'conv') {
			const K = take(l.K.length);
			return { ...l, K, b: take(l.b.length) };
		}
		return l;
	});
	return { ...net, layers };
}

// --- training ---

export interface DeepTrainOptions {
	optimizer: OptimizerConfig;
	/** Rows per update; default all. Batches follow the data order unless `shuffle`. */
	batchSize?: number;
	weightDecay?: number;
	/** Shuffle the rows before every epoch, with `rng`. */
	shuffle?: boolean;
	/** Source of dropout masks (and of the shuffles). Required when the net has dropout. */
	rng?: Rng;
	/** Indices of layers whose parameters stay fixed (their gradient is set to zero). */
	frozen?: readonly number[];
}

export interface DeepCurvePoint {
	net: DeepNet;
	/** Evaluation-mode loss on the training rows (no penalty, no dropout). */
	train: number;
	/** Evaluation-mode loss on the validation rows, if given. */
	val: number;
	/** Mean training-mode batch loss during the epoch (with penalty and dropout), as Keras logs it. */
	running: number;
}

export interface DeepTrainer {
	readonly epoch: number;
	readonly net: DeepNet;
	readonly points: readonly DeepCurvePoint[];
	/** The dropout masks of the last update (one per dropout layer). */
	readonly lastMasks: readonly Matrix[];
	step(): DeepCurvePoint;
}

export function createDeepTrainer(
	start: DeepNet,
	train: { X: Matrix; Y: Matrix },
	val: { X: Matrix; Y: Matrix } | null,
	opts: DeepTrainOptions
): DeepTrainer {
	const n = train.X.length;
	const batch = Math.min(opts.batchSize ?? n, n);
	const order = Array.from({ length: n }, (_, i) => i);
	let net = start;
	let params = deepParams(net);
	let state: OptimizerState = initOptimizerState(params.length);
	let epoch = 0;
	let lastMasks: Matrix[] = [];
	const point = (running: number): DeepCurvePoint => ({
		net,
		train: evalLoss(net, train.X, train.Y),
		val: val ? evalLoss(net, val.X, val.Y) : NaN,
		running
	});
	const points: DeepCurvePoint[] = [point(NaN)];
	return {
		get epoch() {
			return epoch;
		},
		get net() {
			return net;
		},
		get points() {
			return points;
		},
		get lastMasks() {
			return lastMasks;
		},
		step() {
			if (opts.shuffle && opts.rng) {
				for (let i = n - 1; i > 0; i--) {
					const j = Math.floor(opts.rng.next() * (i + 1));
					[order[i], order[j]] = [order[j], order[i]];
				}
			}
			let running = 0;
			for (let s = 0; s < n; s += batch) {
				const idx = order.slice(s, s + batch);
				const g = deepGradient(
					net,
					idx.map((i) => train.X[i]),
					idx.map((i) => train.Y[i]),
					{ weightDecay: opts.weightDecay, rng: opts.rng }
				);
				running += g.loss * idx.length;
				lastMasks = g.masks;
				const grads = opts.frozen?.length
					? g.grads.map((gr, l) => (gr && opts.frozen!.includes(l) ? zeroGrad(gr) : gr))
					: g.grads;
				({ params, state } = optimizerStep(opts.optimizer, state, params, flattenGrads(grads)));
				net = withDeepParams(g.net, params);
			}
			epoch++;
			const p = point(running / n);
			points.push(p);
			return p;
		}
	};
}
