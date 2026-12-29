/**
 * One-column versions of scikit-learn's scalers and transformers: StandardScaler, MinMaxScaler,
 * RobustScaler, QuantileTransformer and PowerTransformer. Each `fit…` returns the fitted
 * statistics and a `transform(x)` that maps any value, also one outside the training data, the
 * way sklearn's `transform` does.
 */

export type ScalerKind = 'standard' | 'minmax' | 'robust' | 'quantile' | 'power';
export type QuantileOutput = 'uniform' | 'normal';
export type PowerMethod = 'yeo-johnson' | 'box-cox';

export interface FittedScaler {
	kind: ScalerKind;
	transform: (x: number) => number;
}

const mean = (x: readonly number[]) => x.reduce((s, v) => s + v, 0) / x.length;
/** Population variance (ddof = 0), as numpy's `var` and sklearn's scalers use. */
const variance = (x: readonly number[]) => {
	const m = mean(x);
	return x.reduce((s, v) => s + (v - m) ** 2, 0) / x.length;
};
const sorted = (x: readonly number[]) => [...x].sort((a, b) => a - b);
const clampIdx = (i: number, n: number) => Math.min(n - 1, Math.max(0, i));

/** numpy's default percentile (method 'linear'); `q` in [0, 100]. */
export function percentile(x: readonly number[], q: number): number {
	const s = sorted(x);
	const vi = ((s.length - 1) * q) / 100;
	const lo = Math.floor(vi);
	const g = vi - lo;
	const a = s[clampIdx(lo, s.length)];
	const b = s[clampIdx(lo + 1, s.length)];
	return a + g * (b - a);
}

/** numpy's percentile with method 'averaged_inverted_cdf' (QuantileTransformer), `q` in [0, 1]. */
function averagedInvertedCdf(s: readonly number[], q: number): number {
	const n = s.length;
	const vi = n * q - 1;
	const lo = Math.floor(vi);
	const gamma = vi - lo === 0 ? 0.5 : 1;
	const a = s[clampIdx(lo, n)];
	const b = s[clampIdx(lo + 1, n)];
	return a + gamma * (b - a);
}

/** numpy's `interp` for increasing `xp` (ties allowed): constant beyond both ends. */
export function interp(x: number, xp: readonly number[], fp: readonly number[]): number {
	const n = xp.length;
	if (x < xp[0]) return fp[0];
	if (x >= xp[n - 1]) return fp[n - 1];
	// Largest j with xp[j] <= x (then x < xp[j + 1], so the slope is finite)
	let lo = 0;
	let hi = n - 1;
	while (hi - lo > 1) {
		const mid = (lo + hi) >> 1;
		if (xp[mid] <= x) lo = mid;
		else hi = mid;
	}
	if (x === xp[lo]) return fp[lo];
	return ((fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo])) * (x - xp[lo]) + fp[lo];
}

/**
 * Inverse of the standard normal CDF (Wichura's AS 241, PPND16), accurate to about 1e-16.
 * Returns ±Infinity at 0 and 1.
 */
/* eslint-disable no-loss-of-precision -- the published AS 241 coefficients, digits as printed */
export function normalPpf(p: number): number {
	if (p <= 0) return -Infinity;
	if (p >= 1) return Infinity;
	const q = p - 0.5;
	if (Math.abs(q) <= 0.425) {
		const r = 0.180625 - q * q;
		return (
			(q *
				(((((((r * 2509.0809287301226727 + 33430.575583588128105) * r + 67265.770927008700853) * r +
					45921.953931549871457) *
					r +
					13731.693765509461125) *
					r +
					1971.5909503065514427) *
					r +
					133.14166789178437745) *
					r +
					3.387132872796366608)) /
			(((((((r * 5226.495278852545925 + 28729.085735721942674) * r + 39307.89580009271061) * r +
				21213.794301586595867) *
				r +
				5394.1960214247511077) *
				r +
				687.1870074920579083) *
				r +
				42.313330701600911252) *
				r +
				1)
		);
	}
	let r = q < 0 ? p : 1 - p;
	r = Math.sqrt(-Math.log(r));
	let v: number;
	if (r <= 5) {
		r -= 1.6;
		v =
			(((((((r * 7.7454501427834140764e-4 + 0.0227238449892691845833) * r +
				0.24178072517745061177) *
				r +
				1.27045825245236838258) *
				r +
				3.64784832476320460504) *
				r +
				5.7694972214606914055) *
				r +
				4.6303378461565452959) *
				r +
				1.42343711074968357734) /
			(((((((r * 1.05075007164441684324e-9 + 5.475938084995344946e-4) * r +
				0.0151986665636164571966) *
				r +
				0.14810397642748007459) *
				r +
				0.68976733498510000455) *
				r +
				1.6763848301838038494) *
				r +
				2.05319162663775882187) *
				r +
				1);
	} else {
		r -= 5;
		v =
			(((((((r * 2.01033439929228813265e-7 + 2.71155556874348757815e-5) * r +
				0.0012426609473880784386) *
				r +
				0.026532189526576123093) *
				r +
				0.29656057182850489123) *
				r +
				1.7848265399172913358) *
				r +
				5.4637849111641143699) *
				r +
				6.6579046435011037772) /
			(((((((r * 2.04426310338993978564e-15 + 1.4215117583164458887e-7) * r +
				1.8463183175100546818e-5) *
				r +
				7.868691311456132591e-4) *
				r +
				0.0148753612908506148525) *
				r +
				0.13692988092273580531) *
				r +
				0.59983220655588793769) *
				r +
				1);
	}
	return q < 0 ? -v : v;
}
/* eslint-enable no-loss-of-precision */

// --- The scalers ----------------------------------------------------------------------------

/** StandardScaler: z = (x − mean) / sd, with the population sd. */
export function fitStandard(x: readonly number[]) {
	const m = mean(x);
	const sd = Math.sqrt(variance(x)) || 1;
	return { kind: 'standard' as const, mean: m, sd, transform: (v: number) => (v - m) / sd };
}

/** MinMaxScaler: x' = (x − min) / (max − min); new values outside the range land outside [0, 1]. */
export function fitMinMax(x: readonly number[]) {
	const min = Math.min(...x);
	const max = Math.max(...x);
	const range = max - min || 1;
	return { kind: 'minmax' as const, min, max, transform: (v: number) => (v - min) / range };
}

/** RobustScaler: x' = (x − median) / (Q₇₅ − Q₂₅), or another `quantileRange`. */
export function fitRobust(x: readonly number[], quantileRange: [number, number] = [25, 75]) {
	const median = percentile(x, 50);
	const qLo = percentile(x, quantileRange[0]);
	const qHi = percentile(x, quantileRange[1]);
	const iqr = qHi - qLo || 1;
	return {
		kind: 'robust' as const,
		median,
		qLo,
		qHi,
		iqr,
		transform: (v: number) => (v - median) / iqr
	};
}

const BOUNDS_THRESHOLD = 1e-7;
const EPS = 2 ** -52;

/**
 * QuantileTransformer: maps x to its rank in the training data (the empirical CDF, interpolated
 * between `nQuantiles` quantiles), then for `normal` output through the inverse normal CDF.
 * Values beyond the training range are clipped to 0 / 1 (or ±5.2 for normal output).
 */
export function fitQuantile(
	x: readonly number[],
	{ output = 'uniform', nQuantiles = 1000 }: { output?: QuantileOutput; nQuantiles?: number } = {}
) {
	const s = sorted(x);
	// np.linspace(0, 1, n): i · step, last one exactly 1; nanpercentile gets refs·100 and divides by 100
	const step = 1 / (nQuantiles - 1);
	const references = Array.from({ length: nQuantiles }, (_, i) =>
		i === nQuantiles - 1 ? 1 : i * step
	);
	const quantiles = references.map((r) => averagedInvertedCdf(s, (r * 100) / 100));
	const negQ = quantiles.map((q) => -q).reverse();
	const negR = references.map((r) => -r).reverse();
	const lo = quantiles[0];
	const hi = quantiles[nQuantiles - 1];
	const clipMin = normalPpf(BOUNDS_THRESHOLD - EPS);
	const clipMax = normalPpf(1 - (BOUNDS_THRESHOLD - EPS));
	const transform = (v: number) => {
		// Interpolate from both ends and average, so tied quantiles map to their middle
		let u = 0.5 * (interp(v, quantiles, references) - interp(-v, negQ, negR));
		if (output === 'uniform') {
			if (v === hi) u = 1;
			if (v === lo) u = 0;
			return u;
		}
		if (v + BOUNDS_THRESHOLD > hi) u = 1;
		if (v - BOUNDS_THRESHOLD < lo) u = 0;
		return Math.min(clipMax, Math.max(clipMin, normalPpf(u)));
	};
	return { kind: 'quantile' as const, output, quantiles, references, transform };
}

/** Yeo–Johnson transform with parameter λ (scipy's numerically stable form). */
export function yeoJohnson(x: number, lambda: number): number {
	if (x >= 0) {
		return Math.abs(lambda) < EPS ? Math.log1p(x) : Math.expm1(lambda * Math.log1p(x)) / lambda;
	}
	return Math.abs(lambda - 2) < EPS
		? -Math.log1p(-x)
		: -Math.expm1((2 - lambda) * Math.log1p(-x)) / (2 - lambda);
}

/** Box–Cox transform with parameter λ; needs x &gt; 0. */
export function boxCox(x: number, lambda: number): number {
	return lambda === 0 ? Math.log(x) : Math.expm1(lambda * Math.log(x)) / lambda;
}

/** Profile log-likelihood of λ under a normal model for the transformed data (scipy's llf). */
export function powerLogLikelihood(
	x: readonly number[],
	lambda: number,
	method: PowerMethod
): number {
	const n = x.length;
	const f = method === 'box-cox' ? boxCox : yeoJohnson;
	const logVar = Math.log(variance(x.map((v) => f(v, lambda))));
	const jacobian =
		method === 'box-cox'
			? x.reduce((s, v) => s + Math.log(v), 0)
			: x.reduce((s, v) => s + Math.sign(v) * Math.log1p(Math.abs(v)), 0);
	return (-n / 2) * logVar + (lambda - 1) * jacobian;
}

/** Brent's minimiser on [a, b] (golden section + parabolic steps). */
function brentMin(f: (v: number) => number, a: number, b: number, tol = 1e-11): number {
	const C = (3 - Math.sqrt(5)) / 2;
	let x = a + C * (b - a);
	let w = x;
	let v = x;
	let fx = f(x);
	let fw = fx;
	let fv = fx;
	let d = 0;
	let e = 0;
	for (let it = 0; it < 500; it++) {
		const m = (a + b) / 2;
		const tol1 = tol * Math.abs(x) + 1e-12;
		const tol2 = 2 * tol1;
		if (Math.abs(x - m) <= tol2 - (b - a) / 2) break;
		let golden = true;
		if (Math.abs(e) > tol1) {
			let r = (x - w) * (fx - fv);
			let q = (x - v) * (fx - fw);
			let p = (x - v) * q - (x - w) * r;
			q = 2 * (q - r);
			if (q > 0) p = -p;
			else q = -q;
			r = e;
			e = d;
			if (Math.abs(p) < Math.abs(0.5 * q * r) && p > q * (a - x) && p < q * (b - x)) {
				d = p / q;
				const u = x + d;
				if (u - a < tol2 || b - u < tol2) d = x < m ? tol1 : -tol1;
				golden = false;
			}
		}
		if (golden) {
			e = (x < m ? b : a) - x;
			d = C * e;
		}
		const u = Math.abs(d) >= tol1 ? x + d : x + (d > 0 ? tol1 : -tol1);
		const fu = f(u);
		if (fu <= fx) {
			if (u < x) b = x;
			else a = x;
			[v, fv, w, fw, x, fx] = [w, fw, x, fx, u, fu];
		} else {
			if (u < x) a = u;
			else b = u;
			if (fu <= fw || w === x) {
				[v, fv, w, fw] = [w, fw, u, fu];
			} else if (fu <= fv || v === x || v === w) {
				v = u;
				fv = fu;
			}
		}
	}
	return x;
}

/** The maximum-likelihood λ, as scipy's `yeojohnson` / `boxcox` (and PowerTransformer) find it. */
export function powerLambda(x: readonly number[], method: PowerMethod): number {
	return brentMin((l) => -powerLogLikelihood(x, l, method), -8, 8);
}

/**
 * PowerTransformer: a Yeo–Johnson or Box–Cox transform with the maximum-likelihood λ, which makes
 * the column as close to normal as a power can, followed by standardising (`standardize = true`).
 */
export function fitPower(
	x: readonly number[],
	{
		method = 'yeo-johnson',
		standardize = true
	}: { method?: PowerMethod; standardize?: boolean } = {}
) {
	if (method === 'box-cox' && x.some((v) => v <= 0)) {
		throw new Error('Box-Cox needs strictly positive data');
	}
	const lambda = powerLambda(x, method);
	const f = method === 'box-cox' ? boxCox : yeoJohnson;
	const t = x.map((v) => f(v, lambda));
	const m = standardize ? mean(t) : 0;
	const sd = standardize ? Math.sqrt(variance(t)) || 1 : 1;
	return {
		kind: 'power' as const,
		method,
		lambda,
		mean: m,
		sd,
		transform: (v: number) => (f(v, lambda) - m) / sd
	};
}
