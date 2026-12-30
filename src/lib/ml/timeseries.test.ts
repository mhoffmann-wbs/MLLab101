import { describe, expect, it } from 'vitest';
import {
	additiveDesign,
	additiveMse,
	additivePredict,
	changepointCandidates,
	changepointLasso,
	fitAdditive,
	fromAmplitude,
	priorScaleToAlpha,
	toAmplitude,
	trendFromKnots
} from './additive.ts';
import {
	arimaForecast,
	arimaSearch,
	arimaSigma2,
	cssObjective,
	fitArima,
	isInvertible,
	type ArimaModel
} from './arima.ts';
import { etsForecast, etsHeuristicInitSm, etsRun, etsSse, fitEts } from './ets.ts';
import {
	buildDirectFeatures,
	buildFeatures,
	directForecast,
	featureRow,
	recursiveForecast
} from './lagFeatures.ts';
import { fitLinear, predictRow } from './linear.ts';
import { nelderMead } from './optimize.ts';
import { expectClose, fx } from './testing.ts';
import {
	acf,
	baselineForecast,
	decompose,
	type DecompositionModel,
	difference,
	type FitPredict,
	forwardTotalRows,
	mae,
	mape,
	mase,
	pacf,
	rmse,
	targetOverlap,
	timeSeriesCv,
	timeSeriesSplit,
	type Baseline
} from './timeseries.ts';

const closeAll = (a: number[], b: (number | null)[], rel = 1e-9, abs = 1e-10) => {
	expect(a.length).toBe(b.length);
	a.forEach((v, i) => (b[i] === null ? expect(v).toBeNaN() : expectClose(v, b[i]!, rel, abs)));
};

describe('decomposition', () => {
	for (const c of fx.decompose)
		it(`matches seasonal_decompose (${c.model}, period ${c.period})`, () => {
			const d = decompose(c.y, c.period, c.model as DecompositionModel);
			closeAll(d.trend, c.trend, 1e-12);
			closeAll(d.seasonal, c.seasonal, 1e-10, 1e-10);
			closeAll(d.resid, c.resid, 1e-9, 1e-9);
		});
});

describe('baselines and metrics', () => {
	for (const [name, b] of [
		['monthly', fx.baselines],
		['weekly, h > m', fx.baselinesWeekly]
	] as const)
		for (const method of ['naive', 'seasonalNaive', 'mean', 'drift'] as Baseline[])
			it(`${name}: ${method} forecast and its errors`, () => {
				const f = baselineForecast(b.train, b.test.length, method, b.m);
				closeAll(f, b.forecasts[method], 1e-12);
				expectClose(mae(b.test, f), b.mae[method], 1e-12);
				expectClose(rmse(b.test, f), b.rmse[method], 1e-12);
				expectClose(mape(b.test, f), b.mape[method], 1e-12);
				expectClose(mase(b.test, f, b.train, b.m), b.mase[method], 1e-12);
			});
});

describe('exponential smoothing', () => {
	for (const c of fx.ets) {
		const init = {
			level: c.known.initial_level,
			trend: 'initial_trend' in c.known ? (c.known.initial_trend as number) : undefined,
			seasonal: 'initial_seasonal' in c.known ? (c.known.initial_seasonal as number[]) : undefined,
			seasonType: 'seasonal' in c && c.seasonal === 'mul' ? ('mul' as const) : undefined
		};
		const params = {
			alpha: c.params.smoothing_level,
			beta: 'smoothing_trend' in c.params ? (c.params.smoothing_trend as number) : undefined,
			gamma: 'smoothing_seasonal' in c.params ? (c.params.smoothing_seasonal as number) : undefined
		};
		const which = { trend: params.beta !== undefined, seasonal: params.gamma !== undefined };

		it(`${c.name}: fitted values and forecast with known parameters match statsmodels`, () => {
			const run = etsRun(c.y, params, init);
			closeAll(run.fitted, c.fitted, 1e-10);
			const f = etsForecast(run, 12);
			if (params.gamma === undefined) closeAll(f, c.forecast, 1e-10);
			else {
				// At h = m statsmodels reuses the seasonal state from before the last update (it copies
				// s[n−1] over s[n+m−1]); we use the textbook s_{n+h−m}, the latest state.
				closeAll(f.slice(0, 11), c.forecast.slice(0, 11), 1e-10);
				const base = run.last.level + 12 * run.last.trend;
				const s12 = run.last.seasonal[11];
				expectClose(f[11], init.seasonType === 'mul' ? base * s12 : base + s12, 1e-12);
				expectClose(run.last.seasonal[11], run.season.at(-1)!, 1e-12);
			}
			expectClose(run.sse, c.sse, 1e-10);
		});

		it(`${c.name}: optimised smoothing parameters reach statsmodels' SSE`, () => {
			const fit = fitEts(c.y, init, which);
			expect(fit.sse).toBeLessThanOrEqual(c.optimized.sse * (1 + 1e-6));
			expect(Math.abs(fit.alpha - c.optimized.alpha)).toBeLessThan(0.02);
		});
	}
});

describe('exponential smoothing: SSE without the state arrays', () => {
	it('etsSse equals etsRun(...).sse exactly, with and without trend and season', () => {
		const y = Array.from(
			{ length: 40 },
			(_, t) => 50 + 0.7 * t + 8 * Math.sin((2 * Math.PI * t) / 4) + ((t * 7) % 5)
		);
		const seasonal = [6, 1, -6, -1];
		const cases = [
			{ params: { alpha: 0.3 }, init: { level: 50 } },
			{ params: { alpha: 0.4, beta: 0.2 }, init: { level: 50, trend: 0.5 } },
			{ params: { alpha: 0.2, beta: 0.1, gamma: 0.3 }, init: { level: 50, trend: 0.5, seasonal } },
			{
				params: { alpha: 0.2, beta: 0.1, gamma: 0.3 },
				init: { level: 50, trend: 0.5, seasonal: [1.1, 1, 0.9, 1], seasonType: 'mul' as const }
			}
		];
		for (const c of cases)
			expect(etsSse(y, c.params, c.init)).toBe(etsRun(y, c.params, c.init).sse);
	});
});

describe("exponential smoothing: statsmodels' heuristic start states", () => {
	for (const [i, c] of fx.etsHeuristic.entries()) {
		const seasonType = c.seasonal === 'mul' ? ('mul' as const) : ('add' as const);
		const label = `case ${i}: n = ${c.y.length}, trend ${c.trend}, season ${c.seasonal ?? 'none'}`;
		const init = etsHeuristicInitSm(c.y, { trend: c.trend, period: c.period, seasonType });

		it(`${label}: level, trend and season match`, () => {
			expectClose(init.level, c.level, 1e-10);
			if (c.initTrend === null) expect(init.trend).toBeUndefined();
			else expectClose(init.trend!, c.initTrend, 1e-10);
			if (c.initSeasonal === null) expect(init.seasonal).toBeUndefined();
			else closeAll(init.seasonal!, c.initSeasonal, 1e-10);
			expect(init.seasonType).toBe(c.seasonal === 'mul' ? 'mul' : undefined);
		});

		if ('optimized' in c && c.optimized)
			it(`${label}: the fit from these states reaches statsmodels' SSE`, () => {
				const fit = fitEts(c.y, init, { trend: true, seasonal: true });
				expect(fit.sse).toBeLessThanOrEqual(c.optimized!.sse * (1 + 1e-6));
				expect(Math.abs(fit.alpha - c.optimized!.alpha)).toBeLessThan(0.02);
			});
	}
});

describe('autocorrelation and ARIMA', () => {
	const a = fx.arima;
	const w = difference(a.y);

	it('ACF and PACF match statsmodels', () => {
		closeAll(acf(a.y, 20), a.acf, 1e-12);
		closeAll(acf(w, 20), a.acfDiff, 1e-12);
		closeAll(pacf(w, 20), a.pacfDiff, 1e-10);
	});

	it('ARIMA(2,1,0) by CSS equals AutoReg on the differences, forecast included', () => {
		const m = fitArima(a.y, { p: 2, d: 1, q: 0 });
		expectClose(m.c, a.ar.const, 1e-10);
		closeAll(m.phi, a.ar.phi, 1e-10);
		expectClose(arimaSigma2(m, a.y), a.ar.sigma2, 1e-10);
		const f = arimaForecast(m, a.y, 10);
		const fd = difference([a.y.at(-1)!, ...f]);
		closeAll(fd, a.ar.forecastDiff, 1e-9);
	});

	it('ARMA(1,1) by CSS is close to the maximum likelihood fit and at least as good on CSS', () => {
		const y = a.arma.y;
		const m = fitArima(y, { p: 1, d: 0, q: 1 });
		const mle: ArimaModel = {
			p: 1,
			d: 0,
			q: 1,
			c: a.arma.const,
			phi: [a.arma.phi],
			theta: [a.arma.theta]
		};
		expect(cssObjective(m, y)).toBeLessThanOrEqual(cssObjective(mle, y) + 1e-9);
		expect(Math.abs(m.phi[0] - a.arma.phi)).toBeLessThan(0.05);
		expect(Math.abs(m.theta[0] - a.arma.theta)).toBeLessThan(0.05);
	});

	it('MA(1): ACF/PACF match statsmodels, CSS is close to MLE, BIC picks the same order', () => {
		const b = fx.arimaMa1;
		closeAll(acf(b.y, 10), b.acf, 1e-12);
		closeAll(pacf(b.y, 10), b.pacf, 1e-10);
		const m = fitArima(b.y, { p: 0, d: 0, q: 1 });
		const mle: ArimaModel = { p: 0, d: 0, q: 1, c: b.const, phi: [], theta: [b.theta] };
		expect(cssObjective(m, b.y)).toBeLessThanOrEqual(cssObjective(mle, b.y) + 1e-9);
		expect(Math.abs(m.theta[0] - b.theta)).toBeLessThan(0.05);
		expect(Math.abs(m.c - b.const)).toBeLessThan(1);
		const best = arimaSearch(b.y, 0, { criterion: 'bic' })[0].model;
		expect([best.p, best.q]).toEqual(b.bicBest);
	});

	it('a shared conditioning length makes CSS fits comparable; the search ranks by the criterion', () => {
		const m = fitArima(a.y, { p: 1, d: 1, q: 0 }, 3);
		// conditioned on 3 values: the same as AR(1) least squares on rows t ≥ 3
		const m1 = fitArima(a.y.slice(2), { p: 1, d: 1, q: 0 });
		expectClose(m.phi[0], m1.phi[0], 1e-10);
		const ranked = arimaSearch(a.y, 1, { pMax: 2, qMax: 1, criterion: 'bic' });
		expect(ranked).toHaveLength(6);
		ranked.slice(1).forEach((r, i) => expect(r.bic).toBeGreaterThanOrEqual(ranked[i].bic));
	});

	it('invertibility: reflection coefficients of the MA polynomial', () => {
		expect(isInvertible([0.5])).toBe(true);
		expect(isInvertible([-0.97])).toBe(false);
		// 1 + 1.2z + 0.5z²: complex roots with |z| = √2, invertible although θ_1 > 1
		expect(isInvertible([1.2, 0.5])).toBe(true);
		// 1 + 0.5z − 0.6z²: a root inside the unit circle although both |θ| < 1
		expect(isInvertible([0.5, -0.6])).toBe(false);
	});

	it('the d = 2 forecast undoes both differences', () => {
		const y = [1, 3, 6, 10, 15, 21, 28];
		const m: ArimaModel = { p: 0, d: 2, q: 0, c: 1, phi: [], theta: [] };
		expect(arimaForecast(m, y, 3)).toEqual([36, 45, 55]);
	});
});

describe('additive (Prophet-style) model', () => {
	const ad = fx.additive;
	const spec = {
		start: ad.start,
		changepoints: ad.changepoints,
		yearlyOrder: ad.yearlyOrder,
		weeklyOrder: ad.weeklyOrder,
		holidays: ad.holidays
	};

	it('design matrix and least squares fit match sklearn', () => {
		const X = additiveDesign(spec, ad.y.length);
		closeAll(X[800], ad.row800, 1e-12, 1e-12);
		const p = fitAdditive(spec, ad.y);
		expectClose(p.intercept, ad.intercept, 1e-8);
		const flat = [p.slope, ...p.deltas, ...p.yearly.flat(), ...p.weekly.flat(), ...p.holidays];
		closeAll(flat, ad.coef, 1e-7, 1e-8);
		expectClose(additiveMse(spec, p, ad.y), ad.mse, 1e-9);
		expectClose(
			additivePredict(spec, p, 800),
			ad.intercept + ad.coef.reduce((s, c, j) => s + c * ad.row800[j], 0),
			1e-9
		);
	});

	it('automatic changepoints: Prophet candidates and a lasso on the slope changes match sklearn', () => {
		const cl = fx.changepointLasso;
		expect(changepointCandidates(ad.y.length)).toEqual(cl.candidates);
		const auto = { ...spec, changepoints: cl.candidates };
		const fit = changepointLasso(auto, ad.y);
		let start: number[] | undefined;
		for (const f of cl.fits) {
			const p = fit(f.alpha, start);
			start = p.deltas;
			// Neighbouring hinges are nearly collinear, so the objective is flat along them; started
			// from sklearn's δ our descent returns to the same point, the gap is sklearn's 1e4 trick.
			closeAll(p.deltas, f.deltas, 1e-3, 1e-3);
			expectClose(p.slope, f.slope, 1e-3);
			expectClose(p.intercept, f.intercept, 1e-3);
		}
		// α = 0 is ordinary least squares with all 25 changepoints
		const ols = fitAdditive(auto, ad.y);
		closeAll(fit(0).deltas, ols.deltas, 1e-6, 1e-6);
	});

	it('the prior scale τ maps to α = σ²·T / (n·yMax·τ)', () => {
		const a = priorScaleToAlpha(0.05, { sigma2: 16, n: 1007, yMax: 140 });
		expectClose(a, (16 * (1006 / 365.25)) / (1007 * 140 * 0.05), 1e-12);
		expectClose(priorScaleToAlpha(0.1, { sigma2: 16, n: 1007, yMax: 140 }), a / 2, 1e-12);
	});

	it('a piecewise line through knots becomes intercept, slope and changepoint deltas', () => {
		const knots = [
			{ day: 0, value: 50 },
			{ day: 400, value: 70 },
			{ day: 800, value: 120 },
			{ day: 1095, value: 100 }
		];
		const t = trendFromKnots(knots);
		expect(t.changepoints).toEqual([400, 800]);
		const p = { ...t, yearly: [], weekly: [], holidays: [] };
		const s0 = {
			start: '2023-01-01',
			changepoints: t.changepoints,
			yearlyOrder: 0,
			weeklyOrder: 0,
			holidays: []
		};
		for (const k of knots) expectClose(additivePredict(s0, p, k.day), k.value, 1e-12, 1e-12);
	});

	it('amplitude and phase convert both ways', () => {
		const pair: [number, number] = [3, -4];
		const { amplitude, phase } = toAmplitude(pair);
		closeAll(fromAmplitude(amplitude, phase), pair, 1e-12, 1e-12);
	});
});

describe('lag features', () => {
	const lf = fx.lagFeatures;
	const spec = { lags: [1, 7], rolling: [7], leakyRolling: [7], dayOfWeek: true };

	it('lags, rolling means and day of week match pandas', () => {
		lf.y.forEach((_, t) => {
			const row = featureRow(lf.y, t, lf.start, { lags: [1], rolling: [], dayOfWeek: true });
			if (row) expectClose(row[0], lf.lag1[t]!, 1e-12);
			const full = featureRow(lf.y, t, lf.start, spec);
			if (lf.roll7[t] === null) return;
			expect(full).not.toBeNull();
			expectClose(full![1], lf.lag7[t]!, 1e-12);
			expectClose(full![2], lf.roll7[t]!, 1e-12);
			expectClose(full![3], lf.roll7Leaky[t]!, 1e-12);
			expect(full![4]).toBe(lf.dow[t]);
		});
	});

	it('the recursive forecast of a linear model matches the sklearn loop', () => {
		const honest = { lags: [1, 7], rolling: [7] };
		const { X, y } = buildFeatures(lf.y, lf.start, honest);
		const m = fitLinear(X, y);
		expectClose(m.intercept, lf.intercept, 1e-9);
		closeAll(m.weights, lf.coef, 1e-9);
		closeAll(
			recursiveForecast(lf.y, lf.start, 14, honest, (row) => predictRow(m, row)),
			lf.recursive,
			1e-9
		);
		expect(() => recursiveForecast(lf.y, lf.start, 1, spec, () => 0)).toThrow();
	});

	it('direct models (one per horizon) and their forecast match sklearn', () => {
		const honest = { lags: [1, 7], rolling: [7], dayOfWeek: true };
		const models = Array.from({ length: 14 }, (_, i) => {
			const { X, y } = buildDirectFeatures(lf.y, lf.start, honest, i + 1);
			return { m: fitLinear(X, y), n: X.length };
		});
		for (const c of lf.direct) {
			const { m, n } = models[c.h - 1];
			expect(n).toBe(c.n);
			expectClose(m.intercept, c.intercept, 1e-9);
			closeAll(m.weights, c.coef, 1e-9);
		}
		closeAll(
			directForecast(
				lf.y,
				lf.start,
				honest,
				models.map(
					({ m }) =>
						(row: number[]) =>
							predictRow(m, row)
				)
			),
			lf.directForecast,
			1e-9
		);
		// h = 1 is the ordinary one-step table
		expect(buildDirectFeatures(lf.y, lf.start, honest, 1)).toEqual(
			buildFeatures(lf.y, lf.start, honest)
		);
		expect(() => buildDirectFeatures(lf.y, lf.start, spec, 2)).toThrow();
	});
});

describe('time series split', () => {
	const ts = fx.tsSplit;
	it('expanding, gap and sliding folds match TimeSeriesSplit', () => {
		expect(timeSeriesSplit(ts.n, 4)).toEqual(ts.expanding);
		expect(timeSeriesSplit(ts.n, 3, { testSize: 5, gap: 2 })).toEqual(ts.gap);
		expect(timeSeriesSplit(ts.n, 4, { maxTrainSize: 10 })).toEqual(ts.sliding);
	});
});

describe('Nelder–Mead', () => {
	it('finds the minimum of the Rosenbrock function', () => {
		const r = nelderMead(([x, y]) => (1 - x) ** 2 + 100 * (y - x * x) ** 2, [-1.2, 1], {
			maxIter: 5000
		});
		expect(r.x[0]).toBeCloseTo(1, 4);
		expect(r.x[1]).toBeCloseTo(1, 4);
	});
});

describe('cross-validation with a gap on multi-step totals', () => {
	const g = fx.gapCv;
	const rows = forwardTotalRows(g.y, 7, 2);
	it('builds the rows like the fixture', () => {
		expect(rows.origins).toEqual(g.origins);
		expect(rows.X).toEqual(g.X);
		expect(rows.y).toEqual(g.target);
	});
	const recent: FitPredict = (_X, y, Xt) => {
		const m = y.slice(-g.recentM);
		return Xt.map(() => m.reduce((a, b) => a + b, 0) / m.length);
	};
	const linear: FitPredict = (X, y, Xt) => {
		const fit = fitLinear(X, y);
		return Xt.map((r) => predictRow(fit, r));
	};
	it.each(['0', '3', '6'] as const)('fold MAEs match sklearn at gap %s', (gap) => {
		const want = g.gaps[gap];
		const opts = { testSize: g.testSize, gap: Number(gap) };
		const r = timeSeriesCv(rows.X, rows.y, g.folds, opts, recent);
		const l = timeSeriesCv(rows.X, rows.y, g.folds, opts, linear);
		closeAll(
			r.map((f) => f.mae),
			want.recent
		);
		closeAll(
			l.map((f) => f.mae),
			want.linear,
			1e-8
		);
		closeAll(
			l.flatMap((f) => f.pred),
			want.linearPred.flat(),
			1e-9
		);
	});
	it('counts the training rows whose target passes the first test origin', () => {
		expect([0, 3, 6, 9].map((gap) => targetOverlap(7, gap))).toEqual([6, 3, 0, 0]);
	});
});
