import type { Matrix } from './linalg.ts';
import { createRng, type Rng } from './rng.ts';

/**
 * UMAP (McInnes, Healy & Melville 2018), the classic algorithm of umap-learn
 * (`compatibility_layout=True`), with exact nearest neighbours:
 *
 * 1. Every point looks at its k nearest neighbours (itself included, as in umap-learn). ρ_i is the
 *    distance to the nearest one; σ_i is set so that Σ_j exp(−(d_ij − ρ_i) / σ_i) = log2 k over
 *    the other k − 1. The weight of the edge i → j is exp(−(d_ij − ρ_i) / σ_i), so the nearest
 *    neighbour always gets 1.
 * 2. The two directions are joined as a fuzzy union, w_ij = a + b − a·b. Edges weaker than
 *    max w / n_epochs are dropped.
 * 3. On the map, the similarity of two points at distance d is 1 / (1 + a d^{2b}); a and b come
 *    from `min_dist`, the distance below which points count as fully similar.
 * 4. Stochastic gradient descent on the cross-entropy between both: every edge pulls its two ends
 *    together, about n_epochs · w / max w times in total, and each pull comes with 5 pushes away from
 *    random points. The step size falls linearly from 1 to 0.
 *
 * Maps are flat, row-major `Float64Array`s of size n × 2, as in `tsne.ts`.
 */

const SMOOTH_K_TOLERANCE = 1e-5;
const MIN_K_DIST_SCALE = 1e-3;

const dist = (a: ArrayLike<number>, b: ArrayLike<number>) => {
	let s = 0;
	for (let j = 0; j < a.length; j++) s += (a[j] - b[j]) ** 2;
	return Math.sqrt(s);
};

/** The k nearest neighbours of every point, itself first (distance 0); ties go to the lower index. */
export function nearestNeighbours(
	X: Matrix,
	k: number
): { indices: number[][]; dists: number[][] } {
	const n = X.length;
	const indices: number[][] = [];
	const dists: number[][] = [];
	for (let i = 0; i < n; i++) {
		const d = X.map((x, j) => ({ j, d: j === i ? 0 : dist(X[i], x) }));
		d.sort((p, q) => p.d - q.d || (p.j === i ? -1 : q.j === i ? 1 : p.j - q.j));
		const top = d.slice(0, k);
		indices.push(top.map((p) => p.j));
		dists.push(top.map((p) => p.d));
	}
	return { indices, dists };
}

/**
 * ρ_i (distance to the nearest other neighbour) and σ_i by bisection so that the k − 1 other
 * neighbours sum to log2 k (umap-learn `smooth_knn_dist`, local_connectivity 1).
 */
export function smoothKnnDist(
	dists: number[][],
	k: number,
	nIter = 64
): { sigma: Float64Array; rho: Float64Array } {
	const n = dists.length;
	const target = Math.log2(k);
	const sigma = new Float64Array(n);
	const rho = new Float64Array(n);
	const all = dists.flat();
	const meanAll = all.reduce((s, v) => s + v, 0) / all.length;
	for (let i = 0; i < n; i++) {
		const row = dists[i];
		const nonZero = row.filter((v) => v > 0);
		if (nonZero.length >= 1) rho[i] = nonZero[0];
		let lo = 0;
		let hi = Infinity;
		let mid = 1;
		for (let it = 0; it < nIter; it++) {
			let psum = 0;
			for (let j = 1; j < row.length; j++) {
				const d = row[j] - rho[i];
				psum += d > 0 ? Math.exp(-d / mid) : 1;
			}
			if (Math.abs(psum - target) < SMOOTH_K_TOLERANCE) break;
			if (psum > target) {
				hi = mid;
				mid = (lo + hi) / 2;
			} else {
				lo = mid;
				mid = hi === Infinity ? mid * 2 : (lo + hi) / 2;
			}
		}
		const meanRow = row.reduce((s, v) => s + v, 0) / row.length;
		const floor = MIN_K_DIST_SCALE * (rho[i] > 0 ? meanRow : meanAll);
		sigma[i] = Math.max(mid, floor);
	}
	return { sigma, rho };
}

export interface UmapGraph {
	n: number;
	nNeighbors: number;
	indices: number[][];
	dists: number[][];
	sigma: Float64Array;
	rho: Float64Array;
	/** Edges in both directions, sorted by (head, tail): the fuzzy union, before pruning. */
	head: Int32Array;
	tail: Int32Array;
	weight: Float64Array;
}

/** The fuzzy neighbour graph (umap-learn `fuzzy_simplicial_set`, set_op_mix_ratio 1). */
export function fuzzyGraph(X: Matrix, nNeighbors: number): UmapGraph {
	const n = X.length;
	const { indices, dists } = nearestNeighbours(X, nNeighbors);
	const { sigma, rho } = smoothKnnDist(dists, nNeighbors);
	// Directed weights i → j
	const directed: Map<number, number>[] = Array.from({ length: n }, () => new Map());
	for (let i = 0; i < n; i++)
		for (let p = 0; p < nNeighbors; p++) {
			const j = indices[i][p];
			if (j === i) continue;
			const d = dists[i][p] - rho[i];
			const w = d <= 0 || sigma[i] === 0 ? 1 : Math.exp(-d / sigma[i]);
			if (w > 0) directed[i].set(j, w);
		}
	// Fuzzy union: a + b − a·b
	const union: Map<number, number>[] = Array.from({ length: n }, () => new Map());
	for (let i = 0; i < n; i++)
		for (const [j, a] of directed[i]) {
			const b = directed[j].get(i) ?? 0;
			const w = a + b - a * b;
			union[i].set(j, w);
			union[j].set(i, w);
		}
	const head: number[] = [];
	const tail: number[] = [];
	const weight: number[] = [];
	for (let i = 0; i < n; i++)
		for (const j of [...union[i].keys()].sort((p, q) => p - q)) {
			head.push(i);
			tail.push(j);
			weight.push(union[i].get(j)!);
		}
	return {
		n,
		nNeighbors,
		indices,
		dists,
		sigma,
		rho,
		head: Int32Array.from(head),
		tail: Int32Array.from(tail),
		weight: Float64Array.from(weight)
	};
}

/**
 * a and b of the map's similarity 1 / (1 + a d^{2b}), fitted by least squares (Levenberg–Marquardt,
 * start a = b = 1, like scipy's `curve_fit`) to 1 below `minDist` and exp(−(d − minDist) / spread)
 * above, on 300 points from 0 to 3·spread (umap-learn `find_ab_params`).
 */
export function findAB(minDist: number, spread = 1): { a: number; b: number } {
	const xs = Array.from({ length: 300 }, (_, i) => (3 * spread * i) / 299);
	const ys = xs.map((x) => (x < minDist ? 1 : Math.exp(-(x - minDist) / spread)));
	const residuals = (a: number, b: number) => xs.map((x, i) => 1 / (1 + a * x ** (2 * b)) - ys[i]);
	const sse = (r: number[]) => r.reduce((s, v) => s + v * v, 0);
	let a = 1;
	let b = 1;
	let lambda = 1e-3;
	let r = residuals(a, b);
	let cost = sse(r);
	for (let it = 0; it < 500; it++) {
		// Jacobian of the residuals
		let jaa = 0;
		let jab = 0;
		let jbb = 0;
		let ga = 0;
		let gb = 0;
		xs.forEach((x, i) => {
			if (x === 0) return;
			const p = x ** (2 * b);
			const den = (1 + a * p) ** 2;
			const da = -p / den;
			const db = (-a * p * 2 * Math.log(x)) / den;
			jaa += da * da;
			jab += da * db;
			jbb += db * db;
			ga += da * r[i];
			gb += db * r[i];
		});
		let improved = false;
		for (let tries = 0; tries < 30; tries++) {
			const A = jaa * (1 + lambda);
			const D = jbb * (1 + lambda);
			const det = A * D - jab * jab;
			const stepA = -(D * ga - jab * gb) / det;
			const stepB = -(A * gb - jab * ga) / det;
			const r2 = residuals(a + stepA, b + stepB);
			const c2 = sse(r2);
			if (Number.isFinite(c2) && c2 < cost) {
				const rel = (cost - c2) / cost;
				a += stepA;
				b += stepB;
				r = r2;
				cost = c2;
				lambda = Math.max(lambda / 10, 1e-12);
				improved = rel > 1e-14;
				break;
			}
			lambda *= 10;
		}
		if (!improved) break;
	}
	return { a, b };
}

/**
 * umap-learn's PCA start: scale the PCA map so that its largest absolute coordinate is 10, add
 * normal noise with sd 1e-4, then stretch each axis to [0, 10].
 */
export function pcaStart(pcaMap: readonly (readonly number[])[], rng: Rng): Float64Array {
	const n = pcaMap.length;
	const maxAbs = Math.max(...pcaMap.flatMap((r) => [Math.abs(r[0]), Math.abs(r[1])]));
	const Y = new Float64Array(n * 2);
	for (let i = 0; i < n; i++)
		for (let d = 0; d < 2; d++) Y[2 * i + d] = (pcaMap[i][d] * 10) / maxAbs + rng.normal(0, 1e-4);
	return rescale(Y);
}

/** A start from a given map (e.g. one you drew), stretched to [0, 10] on each axis like every start. */
export function mapStart(Y: Float64Array): Float64Array {
	return rescale(Y);
}

/** Random start, uniform in [−10, 10]², stretched to [0, 10] like every start. */
export function randomUmapStart(n: number, rng: Rng): Float64Array {
	return rescale(Float64Array.from({ length: 2 * n }, () => -10 + 20 * rng.next()));
}

function rescale(Y: Float64Array): Float64Array {
	const out = new Float64Array(Y.length);
	for (let d = 0; d < 2; d++) {
		let lo = Infinity;
		let hi = -Infinity;
		for (let i = d; i < Y.length; i += 2) {
			lo = Math.min(lo, Y[i]);
			hi = Math.max(hi, Y[i]);
		}
		// A flat axis stays at 0, as umap-learn sets a zero span to 1
		const span = hi - lo || 1;
		for (let i = d; i < Y.length; i += 2) out[i] = (10 * (Y[i] - lo)) / span;
	}
	return out;
}

export interface UmapOptions {
	minDist?: number;
	nEpochs?: number;
	negativeSampleRate?: number;
	learningRate?: number;
	seed?: number;
}

const clip = (v: number) => (v > 4 ? 4 : v < -4 ? -4 : v);

/**
 * The SGD of umap-learn's classic layout, one epoch per `step()`. Negative samples are drawn with
 * `createRng(seed)`, so runs differ from umap-learn's in detail but not in what they produce.
 */
export class UmapRunner {
	readonly a: number;
	readonly b: number;
	readonly nEpochs: number;
	epoch = 0;
	Y: Float64Array;
	readonly head: Int32Array;
	readonly tail: Int32Array;
	readonly #epochsPerSample: Float64Array;
	readonly #epochsPerNegative: Float64Array;
	readonly #nextSample: Float64Array;
	readonly #nextNegative: Float64Array;
	readonly #n: number;
	readonly #alpha0: number;
	readonly #rng: Rng;

	constructor(graph: UmapGraph, start: Float64Array, options: UmapOptions = {}) {
		const {
			minDist = 0.1,
			nEpochs = 500,
			negativeSampleRate = 5,
			learningRate = 1,
			seed = 0
		} = options;
		({ a: this.a, b: this.b } = findAB(minDist));
		this.nEpochs = nEpochs;
		this.#n = graph.n;
		this.#alpha0 = learningRate;
		this.#rng = createRng(seed);
		this.Y = Float64Array.from(start);
		// Drop edges weaker than max / n_epochs: they would be sampled less than once
		const max = Math.max(...graph.weight);
		const keep: number[] = [];
		graph.weight.forEach((w, e) => {
			if (w >= max / nEpochs) keep.push(e);
		});
		this.head = Int32Array.from(keep, (e) => graph.head[e]);
		this.tail = Int32Array.from(keep, (e) => graph.tail[e]);
		this.#epochsPerSample = Float64Array.from(keep, (e) => max / graph.weight[e]);
		this.#epochsPerNegative = this.#epochsPerSample.map((v) => v / negativeSampleRate);
		this.#nextSample = Float64Array.from(this.#epochsPerSample);
		this.#nextNegative = Float64Array.from(this.#epochsPerNegative);
	}

	get done(): boolean {
		return this.epoch >= this.nEpochs;
	}

	/** Run up to `epochs` more epochs. */
	step(epochs = 1): void {
		const { a, b, head, tail, Y } = this;
		const n = this.#n;
		for (let s = 0; s < epochs && !this.done; s++) {
			const t = this.epoch;
			// umap-learn lowers the step after each epoch: epoch t uses 1 − (t − 1) / n_epochs
			const alpha = this.#alpha0 * (t === 0 ? 1 : 1 - (t - 1) / this.nEpochs);
			for (let e = 0; e < head.length; e++) {
				if (this.#nextSample[e] > t) continue;
				const j = head[e];
				const k = tail[e];
				let dx = Y[2 * j] - Y[2 * k];
				let dy = Y[2 * j + 1] - Y[2 * k + 1];
				let d2 = dx * dx + dy * dy;
				const pull = d2 > 0 ? (-2 * a * b * d2 ** (b - 1)) / (a * d2 ** b + 1) : 0;
				const gx = clip(pull * dx);
				const gy = clip(pull * dy);
				Y[2 * j] += gx * alpha;
				Y[2 * j + 1] += gy * alpha;
				Y[2 * k] -= gx * alpha;
				Y[2 * k + 1] -= gy * alpha;
				this.#nextSample[e] += this.#epochsPerSample[e];

				const nNeg = Math.floor((t - this.#nextNegative[e]) / this.#epochsPerNegative[e]);
				for (let p = 0; p < nNeg; p++) {
					const m = Math.floor(this.#rng.next() * n);
					dx = Y[2 * j] - Y[2 * m];
					dy = Y[2 * j + 1] - Y[2 * m + 1];
					d2 = dx * dx + dy * dy;
					if (d2 === 0 && j === m) continue;
					const push = d2 > 0 ? (2 * b) / ((0.001 + d2) * (a * d2 ** b + 1)) : 0;
					if (push > 0) {
						Y[2 * j] += clip(push * dx) * alpha;
						Y[2 * j + 1] += clip(push * dy) * alpha;
					}
				}
				this.#nextNegative[e] += nNeg * this.#epochsPerNegative[e];
			}
			this.epoch++;
		}
	}
}

/** Fit a UMAP map in one go: graph, PCA or given start, all epochs. */
export function umap(
	X: Matrix,
	start: Float64Array,
	{ nNeighbors = 15, ...options }: UmapOptions & { nNeighbors?: number } = {}
): Float64Array {
	const run = new UmapRunner(fuzzyGraph(X, nNeighbors), start, options);
	run.step(run.nEpochs);
	return run.Y;
}

/**
 * The directed weights of point i before the union: its k − 1 nearest other points with
 * w_{j|i} = exp(−(d_ij − ρ_i) / σ_i), nearest first. They add up to log2 k (up to the tolerance of
 * the σ search), and the nearest always gets 1.
 */
export function directedWeights(
	graph: UmapGraph,
	i: number
): { j: number; d: number; w: number }[] {
	const out: { j: number; d: number; w: number }[] = [];
	graph.indices[i].forEach((j, p) => {
		if (j === i) return;
		const d = graph.dists[i][p];
		const x = d - graph.rho[i];
		out.push({ j, d, w: x <= 0 || graph.sigma[i] === 0 ? 1 : Math.exp(-x / graph.sigma[i]) });
	});
	return out;
}

/** The union weights as a dense n × n matrix (0 for pairs without an edge). */
export function weightMatrix(graph: UmapGraph): Float64Array {
	const { n } = graph;
	const W = new Float64Array(n * n);
	for (let e = 0; e < graph.head.length; e++)
		W[graph.head[e] * n + graph.tail[e]] = graph.weight[e];
	return W;
}

/** q is kept within [ε, 1 − ε] so that two points on the same spot cost a lot, not infinitely much. */
export const CE_EPS = 1e-4;

/**
 * The fuzzy-set cross-entropy between the graph (weights w) and the map (q = 1 / (1 + a d^{2b})),
 * summed over all pairs i < j:
 *
 *   w log(w / q) + (1 − w) log((1 − w) / (1 − q)).
 *
 * It is 0 only if every q equals its w. Pairs without an edge (w = 0) only push: they cost
 * −log(1 − q), which grows as the two points get close. `W` is `weightMatrix(graph)`, and `scale`
 * stretches the whole map first.
 */
export function crossEntropy(
	W: Float64Array,
	Y: Float64Array,
	a: number,
	b: number,
	scale = 1
): number {
	const n = Y.length / 2;
	const s2 = scale * scale;
	let ce = 0;
	for (let i = 0; i < n; i++)
		for (let j = i + 1; j < n; j++) {
			const d2 = s2 * ((Y[2 * i] - Y[2 * j]) ** 2 + (Y[2 * i + 1] - Y[2 * j + 1]) ** 2);
			let q = 1 / (1 + a * d2 ** b);
			q = q < CE_EPS ? CE_EPS : q > 1 - CE_EPS ? 1 - CE_EPS : q;
			const w = W[i * n + j];
			if (w > 0) ce += w * Math.log(w / q);
			if (w < 1) ce += (1 - w) * Math.log((1 - w) / (1 - q));
		}
	return ce;
}

/**
 * The stretch c of a map with the lowest cross-entropy, and that cross-entropy: the score of a
 * layout regardless of its size (golden-section search on log c between `lo` and `hi`).
 */
export function bestScale(
	W: Float64Array,
	Y: Float64Array,
	a: number,
	b: number,
	lo = 1e-3,
	hi = 1e3
): { scale: number; ce: number } {
	const loss = (logC: number) => crossEntropy(W, Y, a, b, Math.exp(logC));
	const g = (Math.sqrt(5) - 1) / 2;
	let x0 = Math.log(lo);
	let x1 = Math.log(hi);
	let c = x1 - g * (x1 - x0);
	let d = x0 + g * (x1 - x0);
	let fc = loss(c);
	let fd = loss(d);
	while (x1 - x0 > 1e-5) {
		if (fc < fd) {
			x1 = d;
			d = c;
			fd = fc;
			c = x1 - g * (x1 - x0);
			fc = loss(c);
		} else {
			x0 = c;
			c = d;
			fc = fd;
			d = x0 + g * (x1 - x0);
			fd = loss(d);
		}
	}
	const scale = Math.exp((x0 + x1) / 2);
	return { scale, ce: loss(Math.log(scale)) };
}

/** Every `every`-th epoch of a full run (the start and the end always included), for animation. */
export function umapPath(
	graph: UmapGraph,
	start: Float64Array,
	options: UmapOptions = {},
	every = 5
): { epoch: number; Y: Float64Array }[] {
	const run = new UmapRunner(graph, start, options);
	const path = [{ epoch: 0, Y: Float64Array.from(run.Y) }];
	while (!run.done) {
		run.step(Math.min(every, run.nEpochs - run.epoch));
		path.push({ epoch: run.epoch, Y: Float64Array.from(run.Y) });
	}
	return path;
}
