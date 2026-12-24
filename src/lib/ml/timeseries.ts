/**
 * Basic time-series tools: classical decomposition, baseline forecasts, error metrics,
 * autocorrelation and time-ordered cross-validation splits. Series are plain arrays, oldest
 * first; missing values (the ends of a centred moving average) are NaN.
 */

const mean = (v: ArrayLike<number>) => {
	let s = 0;
	for (let i = 0; i < v.length; i++) s += v[i];
	return s / v.length;
};

/**
 * Centred moving average over one period (statsmodels' filter in `seasonal_decompose`): for an
 * odd period the plain mean of `period` values; for an even one a 2×period average, i.e. weights
 * ½, 1, …, 1, ½ over period + 1 values. NaN where the window does not fit.
 */
export function centredMovingAverage(y: ArrayLike<number>, period: number): number[] {
	const half = Math.floor(period / 2);
	const w =
		period % 2 === 1
			? new Array<number>(period).fill(1 / period)
			: Array.from({ length: period + 1 }, (_, i) => (i === 0 || i === period ? 0.5 : 1) / period);
	return Array.from({ length: y.length }, (_, t) => {
		if (t - half < 0 || t + half >= y.length) return NaN;
		let s = 0;
		for (let k = 0; k < w.length; k++) s += w[k] * y[t - half + k];
		return s;
	});
}

export interface Decomposition {
	trend: number[];
	/** One full-length seasonal series, repeating `pattern`. */
	seasonal: number[];
	/**
	 * Seasonal effect per position in the period; position 0 = the first observation. Additive: sums
	 * to 0. Multiplicative: factors with mean 1.
	 */
	pattern: number[];
	/** Additive: y − trend − seasonal. Multiplicative: the ratio y / (trend · seasonal). */
	resid: number[];
}

export type DecompositionModel = 'additive' | 'multiplicative';

/**
 * Classical decomposition (statsmodels `seasonal_decompose`): additive y = trend + seasonal + residual,
 * or multiplicative y = trend · seasonal · residual.
 */
export function decompose(
	y: ArrayLike<number>,
	period: number,
	model: DecompositionModel = 'additive'
): Decomposition {
	const mult = model === 'multiplicative';
	const trend = centredMovingAverage(y, period);
	const raw = Array.from({ length: period }, (_, i) => {
		const vals: number[] = [];
		for (let t = i; t < y.length; t += period)
			if (!Number.isNaN(trend[t])) vals.push(mult ? y[t] / trend[t] : y[t] - trend[t]);
		return mean(vals);
	});
	const m = mean(raw);
	const pattern = raw.map((v) => (mult ? v / m : v - m));
	const seasonal = Array.from({ length: y.length }, (_, t) => pattern[t % period]);
	const resid = Array.from({ length: y.length }, (_, t) =>
		mult ? y[t] / (trend[t] * seasonal[t]) : y[t] - trend[t] - seasonal[t]
	);
	return { trend, seasonal, pattern, resid };
}

// --- Baselines -----------------------------------------------------------------------

export type Baseline = 'naive' | 'seasonalNaive' | 'mean' | 'drift';

/**
 * Forecast `h` steps after `train` with a simple rule:
 * - naive: repeat the last value; seasonal naive: repeat the last full season (period m);
 * - mean: the training mean; drift: the line through the first and the last value.
 */
export function baselineForecast(
	train: ArrayLike<number>,
	h: number,
	method: Baseline,
	m = 1
): number[] {
	const n = train.length;
	const last = train[n - 1];
	return Array.from({ length: h }, (_, i) => {
		switch (method) {
			case 'naive':
				return last;
			case 'seasonalNaive':
				return train[n - m + (i % m)];
			case 'mean':
				return mean(train);
			case 'drift':
				return last + ((i + 1) * (last - train[0])) / (n - 1);
		}
	});
}

// --- Error metrics -------------------------------------------------------------------

export function mae(y: ArrayLike<number>, yhat: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < y.length; i++) s += Math.abs(y[i] - yhat[i]);
	return s / y.length;
}

export function rmse(y: ArrayLike<number>, yhat: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < y.length; i++) s += (y[i] - yhat[i]) ** 2;
	return Math.sqrt(s / y.length);
}

/** Mean absolute percentage error as a fraction (sklearn `mean_absolute_percentage_error`). */
export function mape(y: ArrayLike<number>, yhat: ArrayLike<number>): number {
	let s = 0;
	for (let i = 0; i < y.length; i++)
		s += Math.abs(y[i] - yhat[i]) / Math.max(Math.abs(y[i]), Number.EPSILON);
	return s / y.length;
}

/**
 * Mean absolute scaled error: MAE divided by the in-sample MAE of the seasonal naive forecast
 * (period m; m = 1 gives the naive one). Below 1 = better than that baseline on the training data.
 */
export function mase(
	y: ArrayLike<number>,
	yhat: ArrayLike<number>,
	train: ArrayLike<number>,
	m = 1
): number {
	let s = 0;
	for (let t = m; t < train.length; t++) s += Math.abs(train[t] - train[t - m]);
	return mae(y, yhat) / (s / (train.length - m));
}

// --- Differencing and autocorrelation ------------------------------------------------

/** y_t − y_{t−lag}, applied `times` times. The result is shorter by lag · times. */
export function difference(y: ArrayLike<number>, times = 1, lag = 1): number[] {
	let out = Array.from(y);
	for (let k = 0; k < times; k++) out = out.slice(lag).map((v, i) => v - out[i]);
	return out;
}

/** Sample autocorrelation for lags 0…nLags (statsmodels `acf`, biased denominator). */
export function acf(y: ArrayLike<number>, nLags: number): number[] {
	const m = mean(y);
	let c0 = 0;
	for (let t = 0; t < y.length; t++) c0 += (y[t] - m) ** 2;
	return Array.from({ length: nLags + 1 }, (_, k) => {
		let s = 0;
		for (let t = 0; t + k < y.length; t++) s += (y[t] - m) * (y[t + k] - m);
		return s / c0;
	});
}

/**
 * Partial autocorrelation for lags 0…nLags by Durbin–Levinson on the sample ACF (statsmodels
 * `pacf(method='ywm')`): the last coefficient of the Yule–Walker AR(k) fit, for each k.
 */
export function pacf(y: ArrayLike<number>, nLags: number): number[] {
	const r = acf(y, nLags);
	const out = [1];
	let phi: number[] = [];
	for (let k = 1; k <= nLags; k++) {
		let num = r[k];
		let den = 1;
		for (let j = 0; j < k - 1; j++) {
			num -= phi[j] * r[k - 1 - j];
			den -= phi[j] * r[j + 1];
		}
		const pkk = num / den;
		phi = [...phi.map((p, j) => p - pkk * phi[k - 2 - j]), pkk];
		out.push(pkk);
	}
	return out;
}

/** ±1.96/√n: autocorrelations inside this band are compatible with white noise. */
export const acfBand = (n: number) => 1.96 / Math.sqrt(n);

// --- Time-ordered cross-validation ----------------------------------------------------

export interface Fold {
	train: number[];
	test: number[];
}

/**
 * Folds that always test on data after the training data (sklearn `TimeSeriesSplit`): the test
 * windows are the last nSplits · testSize points; each training set is everything before its
 * test window minus `gap` points, or only the last `maxTrainSize` of them (a sliding window).
 */
export function timeSeriesSplit(
	n: number,
	nSplits: number,
	{
		testSize,
		gap = 0,
		maxTrainSize
	}: { testSize?: number; gap?: number; maxTrainSize?: number } = {}
): Fold[] {
	const size = testSize ?? Math.floor(n / (nSplits + 1));
	const range = (a: number, b: number) =>
		Array.from({ length: Math.max(0, b - a) }, (_, i) => a + i);
	return Array.from({ length: nSplits }, (_, i) => {
		const testStart = n - (nSplits - i) * size;
		const trainEnd = testStart - gap;
		const trainStart = maxTrainSize ? Math.max(0, trainEnd - maxTrainSize) : 0;
		return { train: range(trainStart, trainEnd), test: range(testStart, testStart + size) };
	});
}
