import { nelderMead } from './optimize.ts';

/**
 * Exponential smoothing with additive trend and an additive or multiplicative season
 * (statsmodels `ExponentialSmoothing`, no damping). With β and γ left out it is simple exponential
 * smoothing (SES); with only γ left out it is Holt's linear trend method.
 *
 *   ŷ_t = ℓ_{t−1} + b_{t−1} + s_{t−m}
 *   ℓ_t = α (y_t − s_{t−m}) + (1 − α)(ℓ_{t−1} + b_{t−1})
 *   b_t = β (ℓ_t − ℓ_{t−1}) + (1 − β) b_{t−1}
 *   s_t = γ (y_t − ℓ_{t−1} − b_{t−1}) + (1 − γ) s_{t−m}
 *
 * With a multiplicative season the seasonal states are factors: ŷ_t = (ℓ_{t−1} + b_{t−1}) · s_{t−m},
 * the level is updated from y_t / s_{t−m} and the season from y_t / (ℓ_{t−1} + b_{t−1}).
 */
export interface EtsParams {
	alpha: number;
	/** Omit for no trend. */
	beta?: number;
	/** Omit for no season. */
	gamma?: number;
}

export interface EtsInit {
	level: number;
	/** Initial trend (0 if the model has none). */
	trend?: number;
	/** Initial seasonal effects s_{−m} … s_{−1}: entry i is used for the observation at position i of the first season. */
	seasonal?: number[];
	/** How the season combines with level and trend: 'add' (default, effects) or 'mul' (factors). */
	seasonType?: 'add' | 'mul';
}

export interface EtsRun {
	/** One-step-ahead fitted values ŷ_t, same length as y. */
	fitted: number[];
	level: number[];
	trend: number[];
	/** Seasonal state after each step (the one updated at t). */
	season: number[];
	sse: number;
	/** Final states, for forecasting. */
	last: { level: number; trend: number; seasonal: number[]; seasonType: 'add' | 'mul' };
}

/** Runs the smoothing recursions over y. */
export function etsRun(y: ArrayLike<number>, params: EtsParams, init: EtsInit): EtsRun {
	const { alpha } = params;
	const hasTrend = params.beta !== undefined;
	const beta = params.beta ?? 0;
	const seasonalInit = params.gamma !== undefined ? (init.seasonal ?? []) : [];
	const m = seasonalInit.length;
	const gamma = params.gamma ?? 0;
	const mul = m > 0 && init.seasonType === 'mul';
	let l = init.level;
	let b = hasTrend ? (init.trend ?? 0) : 0;
	const s = seasonalInit.slice();
	const fitted: number[] = [];
	const level: number[] = [];
	const trend: number[] = [];
	const season: number[] = [];
	let sse = 0;
	for (let t = 0; t < y.length; t++) {
		const st = m ? s[t % m] : 0;
		const yhat = mul ? (l + b) * st : l + b + st;
		fitted.push(yhat);
		sse += (y[t] - yhat) ** 2;
		const lNew = alpha * (mul ? y[t] / st : y[t] - st) + (1 - alpha) * (l + b);
		const bNew = hasTrend ? beta * (lNew - l) + (1 - beta) * b : 0;
		if (m) s[t % m] = gamma * (mul ? y[t] / (l + b) : y[t] - l - b) + (1 - gamma) * st;
		l = lNew;
		b = bNew;
		level.push(l);
		trend.push(b);
		season.push(m ? s[t % m] : 0);
	}
	// Reorder the seasonal states so entry i belongs to the i-th step after the end.
	const seasonal = m ? Array.from({ length: m }, (_, i) => s[(y.length + i) % m]) : [];
	return {
		fitted,
		level,
		trend,
		season,
		sse,
		last: { level: l, trend: b, seasonal, seasonType: mul ? 'mul' : 'add' }
	};
}

/** Forecasts h steps after the end: ℓ_n + k·b_n + s, or (ℓ_n + k·b_n)·s (the season repeats). */
export function etsForecast(run: EtsRun, h: number): number[] {
	const { level, trend, seasonal, seasonType } = run.last;
	const m = seasonal.length;
	return Array.from({ length: h }, (_, i) => {
		const base = level + (i + 1) * trend;
		if (!m) return base;
		return seasonType === 'mul' ? base * seasonal[i % m] : base + seasonal[i % m];
	});
}

/**
 * Simple starting states from the first two seasons (or the first values without a season):
 * level = mean of the first season, trend = mean change per step between the first two seasons,
 * seasonal = first season minus its mean (or divided by it, for a multiplicative season).
 */
export function etsHeuristicInit(
	y: ArrayLike<number>,
	{
		trend = false,
		period = 0,
		seasonType = 'add'
	}: { trend?: boolean; period?: number; seasonType?: 'add' | 'mul' } = {}
): EtsInit {
	const m = Math.max(1, period);
	const first = Array.from({ length: m }, (_, i) => y[i]);
	const level = first.reduce((s, v) => s + v, 0) / m;
	let b = 0;
	if (trend) {
		if (period && y.length >= 2 * m) {
			let d = 0;
			for (let i = 0; i < m; i++) d += (y[m + i] - y[i]) / m;
			b = d / m;
		} else b = y[1] - y[0];
	}
	return {
		level,
		trend: trend ? b : undefined,
		seasonal: period ? first.map((v) => (seasonType === 'mul' ? v / level : v - level)) : undefined,
		...(period && seasonType === 'mul' ? { seasonType } : {})
	};
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

/**
 * The SSE of `etsRun` without building the state arrays: the same arithmetic in the same order, so
 * the result is identical. `fitEts` calls it thousands of times.
 */
export function etsSse(y: ArrayLike<number>, params: EtsParams, init: EtsInit): number {
	const { alpha } = params;
	const hasTrend = params.beta !== undefined;
	const beta = params.beta ?? 0;
	const seasonalInit = params.gamma !== undefined ? (init.seasonal ?? []) : [];
	const m = seasonalInit.length;
	const gamma = params.gamma ?? 0;
	const mul = m > 0 && init.seasonType === 'mul';
	let l = init.level;
	let b = hasTrend ? (init.trend ?? 0) : 0;
	const s = seasonalInit.slice();
	let sse = 0;
	for (let t = 0; t < y.length; t++) {
		const st = m ? s[t % m] : 0;
		const yhat = mul ? (l + b) * st : l + b + st;
		sse += (y[t] - yhat) ** 2;
		const lNew = alpha * (mul ? y[t] / st : y[t] - st) + (1 - alpha) * (l + b);
		const bNew = hasTrend ? beta * (lNew - l) + (1 - beta) * b : 0;
		if (m) s[t % m] = gamma * (mul ? y[t] / (l + b) : y[t] - l - b) + (1 - gamma) * st;
		l = lNew;
		b = bNew;
	}
	return sse;
}

/**
 * Smoothing parameters (in [0, 1]) that minimise the in-sample SSE for the given start states,
 * by Nelder–Mead from a few starts. `which` says which parameters the model has.
 */
export function fitEts(
	y: ArrayLike<number>,
	init: EtsInit,
	which: { trend?: boolean; seasonal?: boolean } = {}
): EtsParams & { sse: number } {
	const pack = (x: number[]): EtsParams => ({
		alpha: clamp01(x[0]),
		beta: which.trend ? clamp01(x[1]) : undefined,
		gamma: which.seasonal ? clamp01(x[which.trend ? 2 : 1]) : undefined
	});
	// Outside [0, 1] the objective grows with the distance, so the simplex walks back in.
	const objective = (x: number[]) => {
		const out = x.reduce((s, v) => s + Math.max(0, -v, v - 1), 0);
		return etsSse(y, pack(x), init) * (1 + out);
	};
	const dims = 1 + (which.trend ? 1 : 0) + (which.seasonal ? 1 : 0);
	// Every combination of 0.1, 0.5 and 0.9 as a start: the SSE can have several valleys (e.g. α = 1
	// with a frozen season against a small α with a fast season).
	const starts: number[][] = [[]];
	for (let d = 0; d < dims; d++)
		starts.splice(
			0,
			starts.length,
			...starts.flatMap((s) => [0.1, 0.5, 0.9].map((v) => [...s, v]))
		);
	let best: { x: number[]; value: number } | null = null;
	for (const s0 of starts) {
		const r = nelderMead(objective, s0, { step: 0.1 });
		if (!best || r.value < best.value) best = r;
	}
	const params = pack(best!.x);
	return { ...params, sse: etsRun(y, params, init).sse };
}

/**
 * statsmodels' `initialization_method="heuristic"` (Hyndman & Athanasopoulos, FPP3 §2.6): with a
 * season, a centred 2×m moving average over the first k = min(5, ⌊n/m⌋) seasons gives the trend
 * line; the season is the average of the detrended values per position (y − MA or y / MA),
 * normalised to sum 0 (or mean 1). Level and trend come from a straight line through the first
 * 10 values of the moving average (of y itself without a season).
 */
export function etsHeuristicInitSm(
	y: ArrayLike<number>,
	{
		trend = false,
		period = 0,
		seasonType = 'add'
	}: { trend?: boolean; period?: number; seasonType?: 'add' | 'mul' } = {}
): EtsInit {
	const n = y.length;
	if (n < 10) throw new Error('needs at least 10 observations');
	let base: number[] = Array.from(y);
	let seasonal: number[] | undefined;
	if (period) {
		const m = period;
		const minObs = 10 + 2 * Math.floor(m / 2);
		if (n < 2 * m || n < minObs) throw new Error('not enough seasons');
		const k = Math.max(Math.min(5, Math.floor(n / m)), Math.ceil(minObs / m));
		const len = Math.min(n, k * m);
		const s = base.slice(0, len);
		// Centred moving average (2×m for even m), NaN where the window does not fit.
		const ma: number[] = new Array<number>(len).fill(NaN);
		const half = Math.floor(m / 2);
		const mean = (from: number) => {
			let sum = 0;
			for (let i = from; i < from + m; i++) sum += s[i];
			return sum / m;
		};
		for (let t = 0; t < len; t++) {
			if (m % 2 === 1) {
				if (t - half >= 0 && t + half < len) ma[t] = mean(t - half);
			} else if (t - half >= 0 && t + half < len) {
				ma[t] = (mean(t - half) + mean(t - half + 1)) / 2;
			}
		}
		const detr = s.map((v, t) => (seasonType === 'mul' ? v / ma[t] : v - ma[t]));
		seasonal = Array.from({ length: m }, (_, i) => {
			let sum = 0;
			let cnt = 0;
			for (let t = i; t < len; t += m)
				if (!Number.isNaN(detr[t])) {
					sum += detr[t];
					cnt++;
				}
			return sum / cnt;
		});
		const avg = seasonal.reduce((a, v) => a + v, 0) / m;
		seasonal = seasonal.map((v) => (seasonType === 'mul' ? v / avg : v - avg));
		base = ma.filter((v) => !Number.isNaN(v));
	}
	// Least-squares line through (1, base[0]) … (10, base[9]).
	const xs = Array.from({ length: 10 }, (_, i) => i + 1);
	const xm = 5.5;
	const ym = base.slice(0, 10).reduce((a, v) => a + v, 0) / 10;
	let sxy = 0;
	let sxx = 0;
	for (let i = 0; i < 10; i++) {
		sxy += (xs[i] - xm) * (base[i] - ym);
		sxx += (xs[i] - xm) ** 2;
	}
	const slope = sxy / sxx;
	return {
		level: ym - slope * xm,
		trend: trend ? slope : undefined,
		seasonal,
		...(period && seasonType === 'mul' ? { seasonType } : {})
	};
}
