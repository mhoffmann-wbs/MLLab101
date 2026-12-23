import { nelderMead } from './optimize.ts';

/**
 * Exponential smoothing with additive trend and season (statsmodels `ExponentialSmoothing`,
 * no damping). With β and γ left out it is simple exponential smoothing (SES); with only γ left
 * out it is Holt's linear trend method.
 *
 *   ŷ_t = ℓ_{t−1} + b_{t−1} + s_{t−m}
 *   ℓ_t = α (y_t − s_{t−m}) + (1 − α)(ℓ_{t−1} + b_{t−1})
 *   b_t = β (ℓ_t − ℓ_{t−1}) + (1 − β) b_{t−1}
 *   s_t = γ (y_t − ℓ_{t−1} − b_{t−1}) + (1 − γ) s_{t−m}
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
	last: { level: number; trend: number; seasonal: number[] };
}

/** Runs the smoothing recursions over y. */
export function etsRun(y: ArrayLike<number>, params: EtsParams, init: EtsInit): EtsRun {
	const { alpha } = params;
	const hasTrend = params.beta !== undefined;
	const beta = params.beta ?? 0;
	const seasonalInit = params.gamma !== undefined ? (init.seasonal ?? []) : [];
	const m = seasonalInit.length;
	const gamma = params.gamma ?? 0;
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
		const yhat = l + b + st;
		fitted.push(yhat);
		sse += (y[t] - yhat) ** 2;
		const lNew = alpha * (y[t] - st) + (1 - alpha) * (l + b);
		const bNew = hasTrend ? beta * (lNew - l) + (1 - beta) * b : 0;
		if (m) s[t % m] = gamma * (y[t] - l - b) + (1 - gamma) * st;
		l = lNew;
		b = bNew;
		level.push(l);
		trend.push(b);
		season.push(m ? s[t % m] : 0);
	}
	// Reorder the seasonal states so entry i belongs to the i-th step after the end.
	const seasonal = m ? Array.from({ length: m }, (_, i) => s[(y.length + i) % m]) : [];
	return { fitted, level, trend, season, sse, last: { level: l, trend: b, seasonal } };
}

/** Forecasts h steps after the end: ℓ_n + k·b_n + s (the season repeats). */
export function etsForecast(run: EtsRun, h: number): number[] {
	const { level, trend, seasonal } = run.last;
	const m = seasonal.length;
	return Array.from({ length: h }, (_, i) => level + (i + 1) * trend + (m ? seasonal[i % m] : 0));
}

/**
 * Simple starting states from the first two seasons (or the first values without a season):
 * level = mean of the first season, trend = mean change per step between the first two seasons,
 * seasonal = first season minus its mean.
 */
export function etsHeuristicInit(
	y: ArrayLike<number>,
	{ trend = false, period = 0 } = {}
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
		seasonal: period ? first.map((v) => v - level) : undefined
	};
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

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
		return etsRun(y, pack(x), init).sse * (1 + out);
	};
	const dims = 1 + (which.trend ? 1 : 0) + (which.seasonal ? 1 : 0);
	let best: { x: number[]; value: number } | null = null;
	for (const s0 of [0.1, 0.5, 0.9]) {
		const r = nelderMead(objective, new Array<number>(dims).fill(s0), { step: 0.1 });
		if (!best || r.value < best.value) best = r;
	}
	const params = pack(best!.x);
	return { ...params, sse: etsRun(y, params, init).sse };
}
