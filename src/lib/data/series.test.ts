import { describe, expect, it } from 'vitest';
import { fitAdditive } from '#lib/ml/additive.ts';
import { arimaSearch, isInvertible } from '#lib/ml/arima.ts';
import {
	acf,
	acfBand,
	baselineForecast,
	decompose,
	difference,
	mae,
	pacf
} from '#lib/ml/timeseries.ts';
import {
	BIKE_SEASON,
	BIKE_TEST_MONTHS,
	bikeRentals,
	lakeLevel,
	parcelShipments,
	zooVisitors,
	ZOO_CHANGEPOINTS
} from './series.ts';

describe('time-series datasets', () => {
	it('bike rentals: 96 consecutive months; decomposition recovers the season; seasonal naive beats naive', () => {
		expect(bikeRentals).toHaveLength(96);
		expect(bikeRentals[0].month).toBe('2017-01-01');
		expect(bikeRentals[95].month).toBe('2024-12-01');
		const y = bikeRentals.map((p) => p.y);
		decompose(y, 12).pattern.forEach((v, i) =>
			expect(Math.abs(v - BIKE_SEASON[i])).toBeLessThan(2.5)
		);
		const train = y.slice(0, -BIKE_TEST_MONTHS);
		const test = y.slice(-BIKE_TEST_MONTHS);
		const err = (m: 'naive' | 'seasonalNaive') => mae(test, baselineForecast(train, 12, m, 12));
		expect(err('seasonalNaive')).toBeLessThan(err('naive') / 3);
	});

	it('lake level: the PACF of the changes cuts off after lag 2 and BIC picks ARIMA(2,1,0)', () => {
		const w = difference(lakeLevel);
		const p = pacf(w, 6);
		const band = acfBand(w.length);
		expect(Math.abs(p[2])).toBeGreaterThan(band);
		p.slice(3).forEach((v) => expect(Math.abs(v)).toBeLessThan(band));
		for (const n of [160, 180]) {
			const ranked = arimaSearch(lakeLevel.slice(0, n), 1, { criterion: 'bic' });
			expect([ranked[0].model.p, ranked[0].model.q]).toEqual([2, 0]);
			// no fit sits on the invertibility boundary (the CSS artefact exact MLE does not have)
			ranked.forEach((r) => expect(isInvertible(r.model.theta)).toBe(true));
		}
	});

	it('parcels: the ACF cuts off after lag 1, the PACF fades, BIC and AIC pick ARIMA(0,0,1)', () => {
		const train = parcelShipments.slice(0, 160);
		const band = acfBand(train.length);
		const a = acf(train, 20);
		expect(a[1]).toBeLessThan(-band);
		a.slice(2).forEach((v) => expect(Math.abs(v)).toBeLessThan(band));
		const p = pacf(train, 6);
		[1, 2, 3].forEach((k) => expect(p[k]).toBeLessThan(-band));
		expect(Math.abs(p[4])).toBeLessThan(band);
		for (const criterion of ['bic', 'aic'] as const)
			for (const n of [160, 180]) {
				const best = arimaSearch(parcelShipments.slice(0, n), 0, { criterion })[0].model;
				expect([best.p, best.q]).toEqual([0, 1]);
				expect(best.theta[0]).toBeCloseTo(-0.6, 1);
			}
		// over-differenced: the lag-1 ACF of the changes is near −0.5 and lower
		expect(acf(difference(train), 1)[1]).toBeLessThan(-0.55);
	});

	it('zoo visitors: the additive fit finds both changepoints and the holidays', () => {
		const spec = {
			start: '2023-01-01',
			changepoints: ZOO_CHANGEPOINTS.map((c) => c.day),
			yearlyOrder: 3,
			weeklyOrder: 3,
			holidays: [
				{ month: 1, day: 1 },
				{ month: 12, day: 24 }
			]
		};
		const fit = fitAdditive(
			spec,
			zooVisitors.map((p) => p.y)
		);
		// deltas are per year: 0.06 and −0.08 per day
		expect(fit.deltas[0]).toBeCloseTo(0.06 * 365.25, -1);
		expect(fit.deltas[1]).toBeCloseTo(-0.08 * 365.25, -1);
		expect(fit.holidays[1]).toBeLessThan(-20);
		expect(zooVisitors.at(-1)!.date).toBe('2025-12-31');
	});
});
