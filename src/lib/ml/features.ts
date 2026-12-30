import { kFold, type Split } from './evaluation.ts';
import { type DistanceFn, neighbors } from './knn.ts';
import { column, dot, solve, type Matrix } from './linalg.ts';
import { fitLinear, mseLinear, predictRow, standardize, type LinearModel } from './linear.ts';
import { logLossLogistic, predictProba, type LogisticModel } from './logistic.ts';
import { sigmoid } from './metrics.ts';
import { growTreeSklearn, treePredict, treeProba, type TreeNode } from './tree.ts';

/**
 * Feature engineering: scaling, encoding, polynomial and interaction columns, and feature
 * selection. Each function mirrors one scikit-learn transformer or selector.
 */

// --- Scaling ------------------------------------------------------------------------------

export interface MinMaxStats {
	min: number[];
	max: number[];
}

/** Rescale every column to [0, 1] with X's own (or the given) min and max, like `MinMaxScaler`. */
export function minMaxScale(X: Matrix, stats?: MinMaxStats): MinMaxStats & { Z: Matrix } {
	const p = X[0]?.length ?? 0;
	const s = stats ?? {
		min: Array.from({ length: p }, (_, j) => Math.min(...column(X, j))),
		max: Array.from({ length: p }, (_, j) => Math.max(...column(X, j)))
	};
	// A constant column maps to 0, as in sklearn (range treated as 1)
	const range = s.min.map((lo, j) => s.max[j] - lo || 1);
	return {
		min: s.min,
		max: s.max,
		Z: X.map((row) => row.map((v, j) => (v - s.min[j]) / range[j]))
	};
}

/** Multiply each column by a factor: a change of unit (km → m is ×1000). */
export const scaleColumns = (X: Matrix, factors: number[]): Matrix =>
	X.map((row) => row.map((v, j) => v * factors[j]));

/** k-nearest-neighbour regression: the mean target of the k nearest rows (`KNeighborsRegressor`). */
export function knnRegress(
	X: Matrix,
	y: ArrayLike<number>,
	query: ArrayLike<number>,
	k: number,
	exclude = -1,
	dist?: DistanceFn
): number {
	const nbs = neighbors(X, query, k, exclude, dist);
	return nbs.reduce((s, nb) => s + y[nb.index], 0) / nbs.length;
}

/**
 * Leave-one-out predictions of KNN regression: each row predicted from all the others
 * (sklearn `cross_val_predict(KNeighborsRegressor(k), X, y, cv=LeaveOneOut())`), and their RMSE.
 */
export function knnRegressLoo(X: Matrix, y: ArrayLike<number>, k: number, dist?: DistanceFn) {
	const pred = X.map((row, i) => knnRegress(X, y, row, k, i, dist));
	let s = 0;
	for (let i = 0; i < pred.length; i++) s += (pred[i] - y[i]) ** 2;
	return { pred, rmse: Math.sqrt(s / pred.length) };
}

/**
 * Plain full-batch gradient descent on the MSE in the features' own units (no internal
 * standardising, unlike `gradientDescentLinear`). With features on very different scales one
 * learning rate is too large for one weight and too small for another. Returns the path
 * including the start; it stops early once the loss is no longer finite.
 */
export function gradientDescentRaw(
	X: Matrix,
	y: ArrayLike<number>,
	start: LinearModel,
	{ learningRate = 1e-4, steps = 100 } = {}
): LinearModel[] {
	const n = X.length;
	const p = start.weights.length;
	let w = start.weights.slice();
	let b = start.intercept;
	const path: LinearModel[] = [{ weights: w.slice(), intercept: b }];
	for (let s = 0; s < steps; s++) {
		let gb = 0;
		const gw = new Array<number>(p).fill(0);
		for (let i = 0; i < n; i++) {
			const r = y[i] - (b + dot(w, X[i]));
			gb += (-2 * r) / n;
			for (let j = 0; j < p; j++) gw[j] += (-2 * r * X[i][j]) / n;
		}
		b -= learningRate * gb;
		w = w.map((v, j) => v - learningRate * gw[j]);
		path.push({ weights: w.slice(), intercept: b });
		if (![b, ...w].every(Number.isFinite)) break;
	}
	return path;
}

/**
 * The largest learning rate for which full-batch gradient descent on the MSE still converges:
 * 2 / λ_max of the Hessian (2/n)·[1 x]ᵀ[1 x]. Found by power iteration.
 */
export function maxStableLearningRate(X: Matrix): number {
	const n = X.length;
	const A = X.map((row) => [1, ...row]);
	const p = A[0].length;
	let v = new Array<number>(p).fill(1);
	let lambda = 0;
	for (let it = 0; it < 500; it++) {
		const Av = A.map((row) => dot(row, v));
		const Hv = Array.from(
			{ length: p },
			(_, j) => (2 / n) * A.reduce((s, row, i) => s + row[j] * Av[i], 0)
		);
		const norm = Math.sqrt(dot(Hv, Hv));
		const next = Hv.map((h) => h / norm);
		const done = Math.abs(norm - lambda) <= 1e-12 * norm;
		lambda = norm;
		v = next;
		if (done) break;
	}
	return 2 / lambda;
}

// --- Encoding categories ------------------------------------------------------------------

export type Drop = 'none' | 'first';

/**
 * One column per category with 1 where the row has that category (`OneHotEncoder`).
 * `drop: 'first'` leaves out the first category, which then becomes the baseline that the
 * intercept describes (`OneHotEncoder(drop='first')`).
 */
export function oneHot(
	values: readonly string[],
	categories: readonly string[],
	drop: Drop = 'none',
	/** 'ignore' gives an unknown category a row of zeros (`handle_unknown='ignore'`). */
	unknown: 'error' | 'ignore' = 'error'
): { Z: Matrix; names: string[] } {
	const kept = drop === 'first' ? categories.slice(1) : categories.slice();
	if (unknown === 'error')
		for (const v of values)
			if (!categories.includes(v)) throw new Error(`oneHot: unknown category ${v}`);
	return {
		Z: values.map((v) => kept.map((c) => (v === c ? 1 : 0))),
		names: kept.map((c) => c)
	};
}

/** One number per category, chosen by you or by an order (`OrdinalEncoder(categories=[…])` uses 0, 1, 2, …). */
export function ordinalEncode(
	values: readonly string[],
	codes: Readonly<Record<string, number>>
): number[] {
	return values.map((v) => {
		if (!(v in codes)) throw new Error(`ordinalEncode: no code for ${v}`);
		return codes[v];
	});
}

/** All orderings of the items, in lexicographic order of their positions (itertools.permutations). */
export function permutations<T>(items: readonly T[]): T[][] {
	if (items.length <= 1) return [items.slice()];
	return items.flatMap((first, i) =>
		permutations([...items.slice(0, i), ...items.slice(i + 1)]).map((rest) => [first, ...rest])
	);
}

/** Name sklearn gives the column of grouped rare categories. */
export const INFREQUENT = 'infrequent_sklearn';

/**
 * Rare categories grouped into one, as `OneHotEncoder(min_frequency=k)` does: every category
 * seen fewer than k times in `values` is mapped to `INFREQUENT`. Returns the mapped values and
 * the column categories (the frequent ones in their given order, then `INFREQUENT` if any).
 */
export function groupInfrequent(
	values: readonly string[],
	categories: readonly string[],
	minFrequency: number
): { categories: string[]; map: (v: string) => string } {
	const counts = new Map<string, number>();
	for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
	const rare = new Set(categories.filter((c) => (counts.get(c) ?? 0) < minFrequency));
	const kept = categories.filter((c) => !rare.has(c));
	return {
		categories: rare.size ? [...kept, INFREQUENT] : kept,
		map: (v) => (rare.has(v) ? INFREQUENT : v)
	};
}

export type HandleUnknown = 'error' | 'ignore' | 'infrequent_if_exist';

/** A one-hot encoder fitted on training values, like `OneHotEncoder(min_frequency, handle_unknown)`. */
export interface FittedOneHot {
	/** Column categories: the frequent ones sorted, then `INFREQUENT` if any category was grouped. */
	columns: string[];
	/** 0/1 rows. An unknown value throws ('error'), gets zeros ('ignore') or goes to the infrequent column. */
	transform: (values: readonly string[]) => Matrix;
}

/**
 * `OneHotEncoder(categories='auto', min_frequency=k, handle_unknown=…)` fitted on `values`. With
 * 'infrequent_if_exist' and no grouped category, an unknown value gets zeros, as in sklearn.
 */
export function fitOneHot(
	values: readonly string[],
	minFrequency = 1,
	handleUnknown: HandleUnknown = 'error'
): FittedOneHot {
	const seen = [...new Set(values)].sort();
	const g = groupInfrequent(values, seen, minFrequency);
	const hasInfrequent = g.categories.includes(INFREQUENT);
	const NONE = '\u0000unknown';
	const map = (v: string) => {
		if (seen.includes(v)) return g.map(v);
		if (handleUnknown === 'error') throw new Error(`Found unknown categories ['${v}']`);
		return handleUnknown === 'infrequent_if_exist' && hasInfrequent ? INFREQUENT : NONE;
	};
	return {
		columns: g.categories,
		transform: (vs) => oneHot(vs.map(map), g.categories, 'none', 'ignore').Z
	};
}

/** Codes 0, 1, 2, … in the given order, as `OrdinalEncoder(categories=[order])` assigns them. */
/**
 * Cyclical encoding of a periodic value (hour of day, month, weekday): the point on a circle,
 * [sin(2πv/period), cos(2πv/period)]. The last value and the first are neighbours, as on a clock.
 */
export const cyclicalEncode = (values: readonly number[], period: number): Matrix =>
	values.map((v) => [Math.sin((2 * Math.PI * v) / period), Math.cos((2 * Math.PI * v) / period)]);

export const codesFromOrder = (order: readonly string[]): Record<string, number> =>
	Object.fromEntries(order.map((c, i) => [c, i]));

/** Smoothing of a target encoding: a fixed m, or sklearn's empirical-Bayes estimate. */
export type Smooth = number | 'auto';

export interface TargetEncoding {
	/** Encoded value per category seen in the fit. */
	encodings: Record<string, number>;
	/** Mean target of the rows the encoder was fitted on: the value of an unseen category. */
	mean: number;
}

/**
 * Target encoding of a continuous target (`TargetEncoder(target_type='continuous').fit`). Each
 * category gets a blend of its mean target ȳ_k and the overall mean ȳ:
 * - smooth = m: (n_k ȳ_k + m ȳ) / (n_k + m), i.e. m pseudo-rows at the overall mean;
 * - smooth = 'auto': λ ȳ_k + (1 − λ) ȳ with λ = n_k σ² / (n_k σ² + s_k² / n_k), where σ² is
 *   the variance of all targets and s_k² the sum of squared deviations within the category.
 *
 * `rows` restricts the fit to some rows (a training fold); categories outside them get ȳ.
 */
export function fitTargetEncoder(
	values: readonly string[],
	y: ArrayLike<number>,
	smooth: Smooth,
	rows?: readonly number[]
): TargetEncoding {
	const idx = rows ?? values.map((_, i) => i);
	const mean = idx.reduce((s, i) => s + y[i], 0) / idx.length;
	const sums = new Map<string, number>();
	const counts = new Map<string, number>();
	for (const i of idx) {
		sums.set(values[i], (sums.get(values[i]) ?? 0) + y[i]);
		counts.set(values[i], (counts.get(values[i]) ?? 0) + 1);
	}
	const encodings: Record<string, number> = {};
	if (smooth === 'auto') {
		const variance = idx.reduce((s, i) => s + (y[i] - mean) ** 2, 0) / idx.length;
		const ss = new Map<string, number>();
		for (const i of idx) {
			const d = y[i] - sums.get(values[i])! / counts.get(values[i])!;
			ss.set(values[i], (ss.get(values[i]) ?? 0) + d * d);
		}
		for (const [c, n] of counts) {
			const lambda = (variance * n) / (variance * n + ss.get(c)! / n);
			const catMean = sums.get(c)! / n;
			encodings[c] = Number.isNaN(lambda) ? mean : lambda * catMean + (1 - lambda) * mean;
		}
	} else {
		for (const [c, n] of counts) {
			const denom = n + smooth;
			encodings[c] = denom === 0 ? mean : (sums.get(c)! + smooth * mean) / denom;
		}
	}
	return { encodings, mean };
}

/** Looks up each value's encoding; an unseen category gets the fitted mean. */
export const targetEncode = (values: readonly string[], enc: TargetEncoding): number[] =>
	values.map((v) => enc.encodings[v] ?? enc.mean);

/**
 * Cross-fitted target encoding of the training rows (`TargetEncoder(cv=KFold(k)).fit_transform`):
 * each row is encoded by an encoder fitted on the other k − 1 folds, so its own target never
 * enters its value. Consecutive folds, no shuffling.
 */
export function targetEncodeCrossFit(
	values: readonly string[],
	y: ArrayLike<number>,
	smooth: Smooth,
	k = 5
): number[] {
	const out = new Array<number>(values.length);
	for (const { train, test } of kFold(values.length, k)) {
		const enc = fitTargetEncoder(values, y, smooth, train);
		for (const i of test) out[i] = enc.encodings[values[i]] ?? enc.mean;
	}
	return out;
}

// --- Polynomial and interaction features --------------------------------------------------

/** Index tuples of degree d over p features, in itertools order (with or without repeats). */
function combinations(p: number, d: number, repeat: boolean): number[][] {
	const out: number[][] = [];
	const rec = (startAt: number, acc: number[]) => {
		if (acc.length === d) {
			out.push(acc.slice());
			return;
		}
		for (let j = startAt; j < p; j++) {
			acc.push(j);
			rec(repeat ? j : j + 1, acc);
			acc.pop();
		}
	};
	rec(0, []);
	return out;
}

export interface PolyOptions {
	interactionOnly?: boolean;
	includeBias?: boolean;
}

/**
 * The exponent of each input feature in each output column, in sklearn's column order:
 * bias, then degree 1, 2, … with combinations in lexicographic order.
 */
export function polynomialPowers(
	p: number,
	degree: number,
	{ interactionOnly = false, includeBias = true }: PolyOptions = {}
): number[][] {
	const powers: number[][] = [];
	if (includeBias) powers.push(new Array<number>(p).fill(0));
	for (let d = 1; d <= degree; d++) {
		for (const combo of combinations(p, d, !interactionOnly)) {
			const pw = new Array<number>(p).fill(0);
			for (const j of combo) pw[j]++;
			powers.push(pw);
		}
	}
	return powers;
}

/** Column name from exponents, as `get_feature_names_out`: "1", "x0", "x0^2", "x0 x1". */
export function powerName(pw: readonly number[], names: readonly string[]): string {
	const parts = pw.flatMap((e, j) => (e === 0 ? [] : [e === 1 ? names[j] : `${names[j]}^${e}`]));
	return parts.length ? parts.join(' ') : '1';
}

/** Evaluate columns given by their exponents on each row. */
export function powerColumns(X: Matrix, powers: readonly (readonly number[])[]): Matrix {
	return X.map((row) => powers.map((pw) => pw.reduce((s, e, j) => s * row[j] ** e, 1)));
}

/** sklearn `PolynomialFeatures(degree, interaction_only, include_bias)`. */
export function polynomialFeatures(
	X: Matrix,
	degree: number,
	options: PolyOptions & { names?: readonly string[] } = {}
): { Z: Matrix; powers: number[][]; names: string[] } {
	const p = X[0]?.length ?? 0;
	const inputNames = options.names ?? Array.from({ length: p }, (_, j) => `x${j}`);
	const powers = polynomialPowers(p, degree, options);
	return {
		Z: powerColumns(X, powers),
		powers,
		names: powers.map((pw) => powerName(pw, inputNames))
	};
}

// --- Feature selection --------------------------------------------------------------------

export const selectColumns = (X: Matrix, cols: readonly number[]): Matrix =>
	X.map((row) => cols.map((j) => row[j]));

/** Fit on the training rows with the given columns, MSE on the test rows. No columns: the mean. */
export function splitMse(
	X: Matrix,
	y: ArrayLike<number>,
	cols: readonly number[],
	split: Split
): number {
	const Xs = selectColumns(X, cols);
	const m = fitLinear(
		split.train.map((i) => Xs[i]),
		split.train.map((i) => y[i])
	);
	return mseLinear(
		m,
		split.test.map((i) => Xs[i]),
		split.test.map((i) => y[i])
	);
}

/**
 * Mean MSE of a linear model with the given columns over `KFold(k)` (no shuffling), i.e. minus
 * sklearn's `cross_val_score(LinearRegression(), X[:, cols], y, cv=KFold(k), scoring='neg_mean_squared_error').mean()`.
 */
export function cvMse(X: Matrix, y: ArrayLike<number>, cols: readonly number[], k = 5): number {
	const splits = kFold(X.length, k);
	return splits.reduce((s, split) => s + splitMse(X, y, cols, split), 0) / splits.length;
}

export interface SelectionStep {
	/** Selected columns after this step, in the order they were added. */
	selected: number[];
	/** CV MSE of each candidate tried in this step (index = column; NaN = already selected). */
	candidates: number[];
	/** The column added in this step. */
	added: number;
	/** CV MSE of `selected`. */
	score: number;
}

/**
 * Greedy forward selection, like `SequentialFeatureSelector(LinearRegression(), direction='forward',
 * scoring='neg_mean_squared_error', cv=KFold(k))`: start with no columns, and in each step add
 * the column whose addition gives the lowest CV MSE (the lowest index on ties). Runs until all
 * columns are in; step s of the path is what sklearn selects with `n_features_to_select = s + 1`.
 */
export function forwardSelection(X: Matrix, y: ArrayLike<number>, k = 5): SelectionStep[] {
	const p = X[0]?.length ?? 0;
	const selected: number[] = [];
	const steps: SelectionStep[] = [];
	while (selected.length < p) {
		const candidates = Array.from({ length: p }, (_, j) =>
			selected.includes(j) ? NaN : cvMse(X, y, [...selected, j], k)
		);
		let added = -1;
		candidates.forEach((v, j) => {
			if (!Number.isNaN(v) && (added < 0 || v < candidates[added])) added = j;
		});
		selected.push(added);
		steps.push({ selected: selected.slice(), candidates, added, score: candidates[added] });
	}
	return steps;
}

// --- Feature hashing ---------------------------------------------------------------------------

/**
 * MurmurHash3 (x86, 32 bit) of a string's UTF-8 bytes, as a signed 32-bit integer, like
 * `sklearn.utils.murmurhash3_32(key, seed)`.
 */
export function murmurhash3_32(key: string, seed = 0): number {
	const bytes = new TextEncoder().encode(key);
	const c1 = 0xcc9e2d51;
	const c2 = 0x1b873593;
	const rotl = (x: number, r: number) => (x << r) | (x >>> (32 - r));
	let h = seed | 0;
	const blocks = bytes.length >> 2;
	for (let i = 0; i < blocks; i++) {
		let k =
			bytes[4 * i] | (bytes[4 * i + 1] << 8) | (bytes[4 * i + 2] << 16) | (bytes[4 * i + 3] << 24);
		k = Math.imul(rotl(Math.imul(k, c1), 15), c2);
		h ^= k;
		h = (Math.imul(rotl(h, 13), 5) + 0xe6546b64) | 0;
	}
	const tail = 4 * blocks;
	let k = 0;
	switch (bytes.length & 3) {
		case 3:
			k ^= bytes[tail + 2] << 16;
		// falls through
		case 2:
			k ^= bytes[tail + 1] << 8;
		// falls through
		case 1:
			k ^= bytes[tail];
			h ^= Math.imul(rotl(Math.imul(k, c1), 15), c2);
	}
	h ^= bytes.length;
	h ^= h >>> 16;
	h = Math.imul(h, 0x85ebca6b);
	h ^= h >>> 13;
	h = Math.imul(h, 0xc2b2ae35);
	h ^= h >>> 16;
	return h | 0;
}

/** Column and sign of one feature name (sklearn `FeatureHasher`): |h| mod n, sign of h if alternating. */
export function hashBucket(
	name: string,
	nFeatures: number,
	alternateSign = true
): { index: number; sign: 1 | -1 } {
	const h = murmurhash3_32(name, 0);
	return { index: Math.abs(h) % nFeatures, sign: alternateSign && h < 0 ? -1 : 1 };
}

/**
 * sklearn `FeatureHasher(n_features, input_type="dict")` for rows of string-valued dicts: every
 * `key=value` adds its sign (±1) to its column; collisions add up.
 */
export function featureHash(
	rows: readonly Record<string, string>[],
	nFeatures: number,
	alternateSign = true
): number[][] {
	return rows.map((r) => {
		const out = new Array<number>(nFeatures).fill(0);
		for (const [key, value] of Object.entries(r)) {
			const { index, sign } = hashBucket(`${key}=${value}`, nFeatures, alternateSign);
			out[index] += sign;
		}
		return out;
	});
}

// --- Building new features -----------------------------------------------------------------

/** The four ways to combine two columns into a new one. */
export type Op = 'add' | 'sub' | 'mul' | 'div';
export const OPS: readonly Op[] = ['add', 'sub', 'mul', 'div'];
export const OP_SYMBOL: Record<Op, string> = { add: '+', sub: '−', mul: '·', div: '/' };
/** The same operators as Python source. */
export const OP_PY: Record<Op, string> = { add: '+', sub: '-', mul: '*', div: '/' };

/** A constructed column: column `a`, combined with column `b` by `op`. */
export interface Construct {
	a: number;
	op: Op;
	b: number;
}

export function applyOp(x: number, op: Op, y: number): number {
	switch (op) {
		case 'add':
			return x + y;
		case 'sub':
			return x - y;
		case 'mul':
			return x * y;
		case 'div':
			return x / y;
	}
}

export const constructColumn = (X: Matrix, c: Construct): number[] =>
	X.map((row) => applyOp(row[c.a], c.op, row[c.b]));

export const constructName = (c: Construct, names: readonly string[]) =>
	`${names[c.a]} ${OP_SYMBOL[c.op]} ${names[c.b]}`;

export const sameConstruct = (c: Construct, d: Construct) =>
	c.a === d.a && c.op === d.op && c.b === d.b;

/**
 * The model's columns: the raw columns (if `keepRaw`) followed by one column per construct, in
 * the order given. This is `np.column_stack([X, a - b, ...])` in the snippets.
 */
export function withConstructs(
	X: Matrix,
	constructs: readonly Construct[],
	keepRaw = true
): Matrix {
	return X.map((row) => [
		...(keepRaw ? row : []),
		...constructs.map((c) => applyOp(row[c.a], c.op, row[c.b]))
	]);
}

/**
 * Every construct from two different columns: for each pair a < b the sum, the difference, the
 * product and both ratios. b − a is left out: it carries the same information as a − b for
 * both a tree (mirrored thresholds) and a linear model (a flipped sign).
 */
export function constructCandidates(p: number): Construct[] {
	const out: Construct[] = [];
	for (let a = 0; a < p; a++)
		for (let b = a + 1; b < p; b++)
			out.push(
				{ a, op: 'add', b },
				{ a, op: 'sub', b },
				{ a, op: 'mul', b },
				{ a, op: 'div', b },
				{ a: b, op: 'div', b: a }
			);
	return out;
}

/**
 * sklearn's penalised logistic regression (C · Σ log loss + ½‖w‖², intercept free) by Newton's
 * method with step halving, so that it also converges on folds that are almost separable,
 * where plain Newton steps overshoot. If the Hessian is numerically singular, a tiny ridge keeps
 * the step finite. The objective is strictly convex, so the optimum is sklearn's.
 */
export function fitLogisticDamped(X: Matrix, y: ArrayLike<number>, C: number): LogisticModel {
	const n = X.length;
	const p = X[0]?.length ?? 0;
	const lambda = 1 / C;
	const objective = (th: number[]) => {
		const m = { intercept: th[0], weights: th.slice(1) };
		return logLossLogistic(m, X, y) * n + 0.5 * lambda * dot(m.weights, m.weights);
	};
	let theta = new Array<number>(p + 1).fill(0);
	let f = objective(theta);
	for (let it = 0; it < 200; it++) {
		const g = new Array<number>(p + 1).fill(0);
		const H = Array.from({ length: p + 1 }, () => new Array<number>(p + 1).fill(0));
		for (let i = 0; i < n; i++) {
			const row = [1, ...X[i]];
			const q = sigmoid(dot(theta, row));
			const r = q - y[i];
			const wq = q * (1 - q);
			for (let a = 0; a <= p; a++) {
				g[a] += r * row[a];
				for (let b = 0; b <= p; b++) H[a][b] += wq * row[a] * row[b];
			}
		}
		for (let a = 1; a <= p; a++) {
			g[a] += lambda * theta[a];
			H[a][a] += lambda;
		}
		if (Math.max(...g.map(Math.abs)) <= 1e-11 * n) break;
		let step: number[];
		try {
			step = solve(H, g);
		} catch {
			const ridge = 1e-9 * (1 + Math.max(...H.map((r, a) => r[a])));
			step = solve(
				H.map((r, a) => r.map((v, b) => (a === b ? v + ridge : v))),
				g
			);
		}
		let t = 1;
		let next = theta.map((v, a) => v - step[a]);
		let fn = objective(next);
		while (!(fn <= f) && t > 1e-12) {
			t /= 2;
			next = theta.map((v, a) => v - t * step[a]);
			fn = objective(next);
		}
		if (!(fn <= f)) break;
		const moved = f - fn;
		theta = next;
		f = fn;
		if (moved === 0) break;
	}
	return { intercept: theta[0], weights: theta.slice(1) };
}

export type Task = 'classification' | 'regression';

/**
 * C of the logistic model: weak enough a penalty that it changes nothing visible, strong enough
 * that columns built from each other (exactly collinear) still have a unique fit. sklearn ≥ 1.10
 * calls it alpha = 1 / C.
 */
export const LOGISTIC_C = 1e4;

/**
 * The two models of the module: a CART tree with a depth limit (`DecisionTreeClassifier` /
 * `DecisionTreeRegressor(max_depth, random_state=0)`, grown in sklearn's split order), or the
 * linear model of the task (`make_pipeline(StandardScaler(), LogisticRegression(C=LOGISTIC_C))`,
 * or `LinearRegression()`).
 */
export type BuildModel = { kind: 'tree'; maxDepth: number } | { kind: 'linear' };

export interface FittedBuild {
	/** Class label (classification) or value (regression). */
	predict: (row: ArrayLike<number>) => number;
	/** Probability of class 1 (classification only). */
	proba?: (row: ArrayLike<number>) => number;
	tree?: TreeNode;
	linear?: LinearModel;
}

const meanOfY = (y: ArrayLike<number>) => Array.from(y).reduce((s, v) => s + v, 0) / y.length;

export function fitBuildModel(
	model: BuildModel,
	task: Task,
	X: Matrix,
	y: ArrayLike<number>
): FittedBuild {
	const p = X[0]?.length ?? 0;
	if (model.kind === 'tree') {
		// sklearn's trees cast X to float32, for fitting and for predicting
		const f32 = (r: ArrayLike<number>) => Array.from(r, Math.fround);
		const tree = growTreeSklearn(X.map(f32), y, {
			criterion: task === 'classification' ? 'gini' : 'squared_error',
			maxDepth: model.maxDepth
		});
		return task === 'classification'
			? {
					tree,
					predict: (r) => treePredict(tree, f32(r)),
					proba: (r) => treeProba(tree, f32(r))[1]
				}
			: { tree, predict: (r) => treePredict(tree, f32(r), true) };
	}
	if (task === 'classification') {
		// make_pipeline(StandardScaler(), LogisticRegression(C=LOGISTIC_C)) on standardised columns
		const { Z, mean, sd } = standardize(X);
		const m = fitLogisticDamped(Z, y, LOGISTIC_C);
		const z = (r: ArrayLike<number>) => Array.from(r, (v, j) => (v - mean[j]) / sd[j]);
		return {
			linear: m,
			predict: (r) => (predictProba(m, z(r)) > 0.5 ? 1 : 0),
			proba: (r) => predictProba(m, z(r))
		};
	}
	const m: LinearModel = p ? fitLinear(X, y) : { weights: [], intercept: meanOfY(y) };
	return { linear: m, predict: (r) => predictRow(m, r) };
}

/** Accuracy (classification) or RMSE (regression) of a fitted model on some rows. */
export function buildScore(f: FittedBuild, task: Task, X: Matrix, y: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < X.length; i++) {
		const v = f.predict(X[i]);
		s += task === 'classification' ? (v === y[i] ? 1 : 0) : (v - y[i]) ** 2;
	}
	return task === 'classification' ? s / X.length : Math.sqrt(s / X.length);
}

export const higherIsBetter = (task: Task) => task === 'classification';

/**
 * Mean score over `KFold(k)` without shuffling: sklearn's `cross_val_score(model, X, y,
 * cv=KFold(k), scoring='accuracy' | 'neg_root_mean_squared_error')` (RMSE with a positive sign).
 */
export function buildCv(model: BuildModel, task: Task, X: Matrix, y: ArrayLike<number>, k = 5) {
	const splits = kFold(X.length, k);
	let s = 0;
	for (const { train, test } of splits) {
		const f = fitBuildModel(
			model,
			task,
			train.map((i) => X[i]),
			train.map((i) => y[i])
		);
		s += buildScore(
			f,
			task,
			test.map((i) => X[i]),
			test.map((i) => y[i])
		);
	}
	return s / splits.length;
}

/**
 * Whether score `a` is better than `b` by more than float noise (relative 1e-9): columns built
 * from others can leave a linear fit unchanged up to the last digits.
 */
export const beats = (task: Task, a: number, b: number) => {
	const tol = 1e-9 * Math.max(1, Math.abs(b));
	return higherIsBetter(task) ? a > b + tol : a < b - tol;
};

export interface ConstructTrial {
	construct: Construct;
	/** CV score of the raw columns plus this construct. */
	cv: number;
}

/**
 * The algorithm's search: add each candidate construct to the raw columns, one at a time, and
 * score it by cross-validation on the training rows. Returns the raw-only score and every trial
 * in candidate order; `best` is the index of the best trial (the first one on exact ties, like
 * Python's max/min), and `improves` says whether it beats the raw columns at all (`beats`).
 */
export function searchConstructs(
	model: BuildModel,
	task: Task,
	X: Matrix,
	y: ArrayLike<number>,
	k = 5
): { raw: number; trials: ConstructTrial[]; best: number; improves: boolean } {
	const raw = buildCv(model, task, X, y, k);
	const p = X[0]?.length ?? 0;
	const trials = constructCandidates(p).map((construct) => ({
		construct,
		cv: buildCv(model, task, withConstructs(X, [construct]), y, k)
	}));
	const hi = higherIsBetter(task);
	let best = 0;
	trials.forEach((t, i) => {
		if (hi ? t.cv > trials[best].cv : t.cv < trials[best].cv) best = i;
	});
	return { raw, trials, best, improves: trials.length > 0 && beats(task, trials[best].cv, raw) };
}
