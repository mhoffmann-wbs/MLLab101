import type { ModelSpec } from './types.ts';

/**
 * t-SNE (sklearn `TSNE(method="exact")`): a 2-D map whose neighbourhoods match the neighbourhoods in
 * the original space.
 *
 * 1. In the original space, every point i spreads a Gaussian over the others. Its width σ_i is set so
 *    that the distribution has the chosen *perplexity* (an effective number of neighbours):
 *    p_{j|i} ∝ exp(−‖x_i − x_j‖² β_i), with β_i = 1 / (2σ_i²). Symmetrised: p_ij = (p_{j|i} + p_{i|j}) / 2n.
 * 2. On the map, a heavy-tailed Student t with one degree of freedom does the same for all pairs at
 *    once: q_ij = w_ij / Σ w, with w_ij = 1 / (1 + ‖y_i − y_j‖²).
 * 3. The loss is KL(P ‖ Q) = Σ p_ij log(p_ij / q_ij). Its gradient is a sum of springs,
 *    ∂KL/∂y_i = 4 Σ_j (p_ij − q_ij) w_ij (y_i − y_j): pairs with p &gt; q attract, pairs with p &lt; q repel.
 *
 * The optimiser is sklearn's: gradient descent with momentum and per-coordinate gains, and "early
 * exaggeration" (P × 12) during the first 250 iterations so that groups form before they settle.
 * Matrices are flat, row-major `Float64Array`s of size n × n (or n × 2 for maps).
 */

/** sklearn's `MACHINE_EPSILON`: the floor for P and Q inside the logarithm. */
const EPS = 2.220446049250313e-16;
const PERPLEXITY_TOLERANCE = 1e-5;
const SEARCH_STEPS = 100;

/** Joint probabilities of a dataset for one perplexity. */
export interface Affinities {
	n: number;
	perplexity: number;
	/** p_ij, symmetric, zero diagonal, sums to 1 (each entry floored at machine epsilon). */
	P: Float64Array;
	/** p_{j|i}, row i sums to 1. */
	conditional: Float64Array;
	/** β_i = 1 / (2σ_i²) of every point's Gaussian. */
	beta: Float64Array;
}

/**
 * Squared Euclidean distances, rounded to float32 like sklearn does before the perplexity search.
 */
export function squaredDistances(X: readonly (readonly number[])[]): Float32Array {
	const n = X.length;
	const D = new Float32Array(n * n);
	for (let i = 0; i < n; i++)
		for (let j = i + 1; j < n; j++) {
			let s = 0;
			const a = X[i];
			const b = X[j];
			for (let k = 0; k < a.length; k++) s += (a[k] - b[k]) ** 2;
			D[i * n + j] = s;
			D[j * n + i] = s;
		}
	return D;
}

/**
 * Binary search for every row's β so that the entropy of p_{·|i} is log(perplexity)
 * (sklearn `_binary_search_perplexity`).
 */
export function conditionalProbabilities(
	D: Float32Array,
	n: number,
	perplexity: number
): { conditional: Float64Array; beta: Float64Array } {
	const P = new Float64Array(n * n);
	const betas = new Float64Array(n);
	const target = Math.log(perplexity);
	for (let i = 0; i < n; i++) {
		let lo = -Infinity;
		let hi = Infinity;
		let beta = 1;
		const row = i * n;
		for (let step = 0; step < SEARCH_STEPS; step++) {
			let sum = 0;
			for (let j = 0; j < n; j++) {
				const v = j === i ? 0 : Math.exp(-D[row + j] * beta);
				P[row + j] = v;
				sum += v;
			}
			if (sum === 0) sum = 1e-8;
			let sumDP = 0;
			for (let j = 0; j < n; j++) {
				P[row + j] /= sum;
				sumDP += D[row + j] * P[row + j];
			}
			const diff = Math.log(sum) + beta * sumDP - target;
			if (Math.abs(diff) <= PERPLEXITY_TOLERANCE) break;
			if (diff > 0) {
				lo = beta;
				beta = hi === Infinity ? beta * 2 : (beta + hi) / 2;
			} else {
				hi = beta;
				beta = lo === -Infinity ? beta / 2 : (beta + lo) / 2;
			}
		}
		betas[i] = beta;
	}
	return { conditional: P, beta: betas };
}

/** p_ij for the rows of X (sklearn `_joint_probabilities`). */
export function affinities(X: readonly (readonly number[])[], perplexity: number): Affinities {
	const n = X.length;
	if (!(perplexity < n)) throw new Error('perplexity must be smaller than the number of points');
	const { conditional, beta } = conditionalProbabilities(squaredDistances(X), n, perplexity);
	const P = new Float64Array(n * n);
	let total = 0;
	for (let i = 0; i < n; i++)
		for (let j = 0; j < n; j++) if (i !== j) total += 2 * conditional[i * n + j];
	total = Math.max(total, EPS);
	for (let i = 0; i < n; i++)
		for (let j = i + 1; j < n; j++) {
			const v = Math.max((conditional[i * n + j] + conditional[j * n + i]) / total, EPS);
			P[i * n + j] = v;
			P[j * n + i] = v;
		}
	return { n, perplexity, P, conditional, beta };
}

/** A map as a flat array [y0x, y0y, y1x, y1y, …]. */
export function flatMap(Y: readonly (readonly number[])[]): Float64Array {
	const out = new Float64Array(Y.length * 2);
	Y.forEach((p, i) => {
		out[2 * i] = p[0];
		out[2 * i + 1] = p[1];
	});
	return out;
}

export function unflatMap(Y: Float64Array): [number, number][] {
	return Array.from({ length: Y.length / 2 }, (_, i) => [Y[2 * i], Y[2 * i + 1]]);
}

/** q_ij of a map, and the Student-t weights w_ij = 1 / (1 + d²) behind it. */
export function mapProbabilities(Y: Float64Array): { Q: Float64Array; W: Float64Array } {
	const n = Y.length / 2;
	const W = new Float64Array(n * n);
	let sum = 0;
	for (let i = 0; i < n; i++)
		for (let j = i + 1; j < n; j++) {
			const dx = Y[2 * i] - Y[2 * j];
			const dy = Y[2 * i + 1] - Y[2 * j + 1];
			const w = 1 / (1 + dx * dx + dy * dy);
			W[i * n + j] = w;
			W[j * n + i] = w;
			sum += 2 * w;
		}
	const Q = new Float64Array(n * n);
	for (let k = 0; k < n * n; k++) Q[k] = W[k] === 0 ? 0 : Math.max(W[k] / sum, EPS);
	return { Q, W };
}

/**
 * KL(P ‖ Q) and its gradient (sklearn `_kl_divergence`). With `exaggeration` &gt; 1, P is scaled first,
 * as during early exaggeration (the returned value then uses the scaled P too).
 */
export function klGradient(
	aff: Affinities,
	Y: Float64Array,
	exaggeration = 1
): { kl: number; grad: Float64Array } {
	const n = aff.n;
	const grad = new Float64Array(2 * n);
	const kl = gradientInto(aff, Y, exaggeration, new Float64Array(n * n), grad, true);
	return { kl, grad };
}

/**
 * The work behind `klGradient`, without allocations: `W` (n × n) and `grad` (2n) are reused buffers.
 * Returns the KL, or NaN when `withKl` is false (the logarithms are the slow part).
 */
function gradientInto(
	aff: Affinities,
	Y: Float64Array,
	exaggeration: number,
	W: Float64Array,
	grad: Float64Array,
	withKl: boolean
): number {
	const n = aff.n;
	const P = aff.P;
	let sum = 0;
	for (let i = 0; i < n; i++) {
		const xi = Y[2 * i];
		const yi = Y[2 * i + 1];
		for (let j = i + 1; j < n; j++) {
			const dx = xi - Y[2 * j];
			const dy = yi - Y[2 * j + 1];
			const w = 1 / (1 + dx * dx + dy * dy);
			W[i * n + j] = w;
			W[j * n + i] = w;
			sum += 2 * w;
		}
	}
	let kl = 0;
	for (let i = 0; i < n; i++) {
		let gx = 0;
		let gy = 0;
		const row = i * n;
		const xi = Y[2 * i];
		const yi = Y[2 * i + 1];
		for (let j = 0; j < n; j++) {
			if (j === i) continue;
			const w = W[row + j];
			const p = P[row + j] * exaggeration;
			const q = Math.max(w / sum, EPS);
			if (withKl) kl += p * Math.log(Math.max(p, EPS) / q);
			const f = (p - q) * w;
			gx += f * (xi - Y[2 * j]);
			gy += f * (yi - Y[2 * j + 1]);
		}
		grad[2 * i] = 4 * gx;
		grad[2 * i + 1] = 4 * gy;
	}
	return withKl ? kl : NaN;
}

export function klDivergence(aff: Affinities, Y: Float64Array | readonly (readonly number[])[]) {
	return klGradient(aff, Y instanceof Float64Array ? Y : flatMap(Y)).kl;
}

/**
 * The two parts of the gradient on point i, as forces (the negative gradient): the pull of the pairs
 * that belong together, 4 Σ p_ij w_ij (y_j − y_i), and the push of all pairs, −4 Σ q_ij w_ij (y_j − y_i).
 */
export function forces(aff: Affinities, Y: Float64Array) {
	const n = aff.n;
	const { Q, W } = mapProbabilities(Y);
	const attract = new Float64Array(2 * n);
	const repel = new Float64Array(2 * n);
	for (let i = 0; i < n; i++)
		for (let j = 0; j < n; j++) {
			if (j === i) continue;
			const k = i * n + j;
			const dx = Y[2 * j] - Y[2 * i];
			const dy = Y[2 * j + 1] - Y[2 * i + 1];
			attract[2 * i] += 4 * aff.P[k] * W[k] * dx;
			attract[2 * i + 1] += 4 * aff.P[k] * W[k] * dy;
			repel[2 * i] -= 4 * Q[k] * W[k] * dx;
			repel[2 * i + 1] -= 4 * Q[k] * W[k] * dy;
		}
	return { attract, repel };
}

export interface TsneOptions {
	/** Total iterations, including the exaggeration phase (sklearn `max_iter`, default 1000). */
	maxIter?: number;
	/** Step size; `'auto'` = max(n / earlyExaggeration / 4, 50), sklearn's default. */
	learningRate?: number | 'auto';
	earlyExaggeration?: number;
	/** Iterations with exaggerated P and momentum 0.5 (sklearn: 250). */
	exaggerationIter?: number;
	minGradNorm?: number;
	nIterWithoutProgress?: number;
}

export interface TsneState {
	/** The map after `iter` iterations. */
	Y: Float64Array;
	iter: number;
	/** True while P is still exaggerated. */
	exaggerated: boolean;
	/** KL(P ‖ Q) of this map with the plain (not exaggerated) P. */
	kl: number;
	/** Set on the last state of a finished run: why it ended. */
	stopped?: TsneStop;
}

/**
 * Why a run ended: all iterations done, sklearn's no-progress rule (the KL, checked every 50
 * iterations, has not beaten its best for more than 300 iterations), or a gradient norm below
 * `minGradNorm`.
 */
export type TsneStop = 'max-iter' | 'no-progress' | 'small-gradient';

/**
 * sklearn's optimiser, one iteration at a time. `step()` runs one iteration and returns false once
 * the run is over (all iterations done, or stopped early like sklearn: no progress or a tiny gradient).
 */
export class TsneRunner {
	readonly aff: Affinities;
	readonly Y: Float64Array;
	iter = 0;
	done = false;
	/** Why the run ended, once `done`. */
	stopReason: TsneStop | null = null;
	readonly maxIter: number;
	readonly exaggerationIter: number;
	readonly exaggeration: number;
	readonly learningRate: number;
	readonly #minGradNorm: number;
	readonly #withoutProgress: number;
	#update: Float64Array;
	#gains: Float64Array;
	#bestError = Number.MAX_VALUE;
	#bestIter = 0;
	#early: boolean;
	#W: Float64Array;
	#grad: Float64Array;

	constructor(aff: Affinities, Y0: Float64Array, options: TsneOptions = {}) {
		this.aff = aff;
		this.Y = Float64Array.from(Y0);
		this.maxIter = options.maxIter ?? 1000;
		this.exaggeration = options.earlyExaggeration ?? 12;
		this.exaggerationIter = Math.min(options.exaggerationIter ?? 250, this.maxIter);
		const lr = options.learningRate ?? 'auto';
		this.learningRate = lr === 'auto' ? Math.max(aff.n / this.exaggeration / 4, 50) : lr;
		this.#minGradNorm = options.minGradNorm ?? 1e-7;
		this.#withoutProgress = options.nIterWithoutProgress ?? 300;
		this.#update = new Float64Array(Y0.length);
		this.#gains = new Float64Array(Y0.length).fill(1);
		this.#early = this.exaggerationIter > 0;
		this.#W = new Float64Array(aff.n * aff.n);
		this.#grad = new Float64Array(Y0.length);
	}

	get exaggerated(): boolean {
		return this.#early;
	}

	step(): boolean {
		if (this.done) return false;
		const i = this.iter;
		const early = this.exaggerated;
		const phaseEnd = early ? this.exaggerationIter : this.maxIter;
		// sklearn only computes the error when it checks for convergence
		const check = (i + 1) % 50 === 0;
		const grad = this.#grad;
		const kl = gradientInto(this.aff, this.Y, early ? this.exaggeration : 1, this.#W, grad, check);
		const momentum = early ? 0.5 : 0.8;
		const update = this.#update;
		const gains = this.#gains;
		let norm = 0;
		for (let k = 0; k < grad.length; k++) {
			if (update[k] * grad[k] < 0) gains[k] += 0.2;
			else gains[k] *= 0.8;
			if (gains[k] < 0.01) gains[k] = 0.01;
			grad[k] *= gains[k];
			norm += grad[k] * grad[k];
			update[k] = momentum * update[k] - this.learningRate * grad[k];
			this.Y[k] += update[k];
		}
		this.iter = i + 1;
		let stop: TsneStop | null = null;
		if (check) {
			const limit = early ? this.exaggerationIter : this.#withoutProgress;
			if (kl < this.#bestError) {
				this.#bestError = kl;
				this.#bestIter = i;
			} else if (i - this.#bestIter > limit) stop = 'no-progress';
			if (Math.sqrt(norm) <= this.#minGradNorm) stop = 'small-gradient';
		}
		if (this.iter >= phaseEnd || stop) {
			if (!early || this.iter >= this.maxIter) {
				this.done = true;
				this.stopReason = this.iter >= this.maxIter ? 'max-iter' : (stop ?? 'max-iter');
			} else {
				// sklearn starts the second phase with a fresh optimiser state
				this.#early = false;
				this.#update.fill(0);
				this.#gains.fill(1);
				this.#bestError = Number.MAX_VALUE;
				this.#bestIter = this.iter;
			}
		}
		return !this.done;
	}

	state(): TsneState {
		return {
			Y: Float64Array.from(this.Y),
			iter: this.iter,
			exaggerated: this.exaggerated,
			kl: klDivergence(this.aff, this.Y),
			...(this.stopReason ? { stopped: this.stopReason } : {})
		};
	}
}

/** Every `every`-th state of a run from Y0 (always the start and the end). */
export function tsnePath(
	aff: Affinities,
	Y0: Float64Array,
	options: TsneOptions & { every?: number } = {}
): TsneState[] {
	const run = new TsneRunner(aff, Y0, options);
	const every = options.every ?? 1;
	const states = [run.state()];
	while (run.step()) if (run.iter % every === 0) states.push(run.state());
	if (states.at(-1)!.iter !== run.iter) states.push(run.state());
	return states;
}

/** sklearn's random start: N(0, 1e-4²) for every coordinate. */
export function randomStart(n: number, normal: () => number): Float64Array {
	return Float64Array.from({ length: 2 * n }, () => 1e-4 * normal());
}

/**
 * The map is the parameter, the affinities are the data. `fit` needs a start, so it uses a fixed
 * tiny spiral (sklearn would use PCA or random numbers); modules call `tsnePath` with their own start.
 */
export const tsne: ModelSpec<Float64Array, Affinities, TsneOptions> = {
	loss: (Y, aff) => klDivergence(aff, Y),
	fit(aff) {
		const Y0 = Float64Array.from({ length: 2 * aff.n }, (_, k) => {
			const i = k >> 1;
			return 1e-4 * i * ((k & 1) === 0 ? Math.cos(i) : Math.sin(i));
		});
		return tsnePath(aff, Y0).at(-1)!.Y;
	},
	path: (aff, start, options) => tsnePath(aff, start, options).map((s) => s.Y)
};

/**
 * The factor c that minimises KL(P ‖ Q(c · Y)): the best size of a map whose layout is fixed
 * (golden-section search on log c between `lo` and `hi`).
 */
export function bestMapScale(aff: Affinities, Y: Float64Array, lo = 0.01, hi = 1000): number {
	const loss = (logC: number) =>
		klDivergence(
			aff,
			Y.map((v) => v * Math.exp(logC))
		);
	const g = (Math.sqrt(5) - 1) / 2;
	let a = Math.log(lo);
	let b = Math.log(hi);
	let c = b - g * (b - a);
	let d = a + g * (b - a);
	let fc = loss(c);
	let fd = loss(d);
	while (b - a > 1e-6) {
		if (fc < fd) {
			b = d;
			d = c;
			fd = fc;
			c = b - g * (b - a);
			fc = loss(c);
		} else {
			a = c;
			c = d;
			fc = fd;
			d = a + g * (b - a);
			fd = loss(d);
		}
	}
	return Math.exp((a + b) / 2);
}

/**
 * Share of points whose nearest other point (Euclidean) has the same label: how well a space or a
 * map keeps the classes together at the smallest scale.
 */
export function nearestNeighbourAgreement(
	points: readonly (readonly number[])[],
	labels: readonly number[]
): number {
	// Each pair once. Every point still meets its candidates in ascending order (j < i from the
	// outer loop, then j > i), so ties go to the first nearest point, as in a plain double loop.
	const n = points.length;
	const best = new Float64Array(n).fill(Infinity);
	const nearest = new Int32Array(n).fill(-1);
	for (let i = 0; i < n; i++) {
		const a = points[i];
		for (let j = i + 1; j < n; j++) {
			const b = points[j];
			let d = 0;
			for (let k = 0; k < a.length; k++) {
				const v = a[k] - b[k];
				d += v * v;
			}
			if (d < best[i]) {
				best[i] = d;
				nearest[i] = j;
			}
			if (d < best[j]) {
				best[j] = d;
				nearest[j] = i;
			}
		}
	}
	let same = 0;
	for (let i = 0; i < n; i++) if (nearest[i] >= 0 && labels[nearest[i]] === labels[i]) same++;
	return same / n;
}

/** q_{j|i} on the map: how much point i "sees" each other point, w_ij / Σ_k w_ik (0 for i itself). */
export function mapNeighbourProbabilities(Y: Float64Array, i: number): number[] {
	const n = Y.length / 2;
	const w = Array.from({ length: n }, (_, j) =>
		j === i ? 0 : 1 / (1 + (Y[2 * i] - Y[2 * j]) ** 2 + (Y[2 * i + 1] - Y[2 * j + 1]) ** 2)
	);
	const s = w.reduce((a, b) => a + b, 0);
	return w.map((v) => v / s);
}

/**
 * Share of each point's k nearest neighbours in A that are also among its k nearest in B (both
 * 2-D, Euclidean). 1 when B keeps every neighbourhood of A.
 */
export function neighboursKept(
	A: readonly (readonly number[])[],
	B: readonly (readonly number[])[],
	k: number
): number {
	const nearest = (P: readonly (readonly number[])[], i: number) =>
		P.map((q, j) => ({
			j,
			d: j === i ? Infinity : (q[0] - P[i][0]) ** 2 + (q[1] - P[i][1]) ** 2
		}))
			.sort((a, b) => a.d - b.d)
			.slice(0, k)
			.map((o) => o.j);
	let kept = 0;
	for (let i = 0; i < A.length; i++) {
		const inB = new Set(nearest(B, i));
		kept += nearest(A, i).filter((j) => inB.has(j)).length;
	}
	return kept / (A.length * k);
}

/**
 * Breaks in a closed curve on a map. `X` holds the curve's points in order (the last one next to
 * the first), `Y` their map positions. Each step from one point to the next is stretched by
 * |ΔY| / |ΔX|; a step stretched more than `factor` times the median stretch counts as a break.
 * 0 means the map draws one closed loop.
 */
export function loopBreaks(
	X: readonly (readonly number[])[],
	Y: readonly (readonly number[])[],
	factor = 6
): number {
	const dist = (a: readonly number[], b: readonly number[]) =>
		Math.sqrt(a.reduce((s, v, d) => s + (v - b[d]) ** 2, 0));
	const n = X.length;
	const stretch = X.map((x, i) => dist(Y[i], Y[(i + 1) % n]) / dist(x, X[(i + 1) % n]));
	const median = [...stretch].sort((a, b) => a - b)[n >> 1];
	return stretch.filter((s) => s > factor * median).length;
}
