import { describe, expect, it } from 'vitest';
import { blobs, moons, seasonalSeries } from './synthetic.ts';

describe('synthetic datasets', () => {
	it('are reproducible from the seed', () => {
		expect(blobs(3)).toEqual(blobs(3));
		expect(blobs(3)).not.toEqual(blobs(4));
		expect(moons(1)).toEqual(moons(1));
	});

	it('blobs: n points per centre around each centre', () => {
		const pts = blobs(1, {
			centers: [
				[0, 0],
				[10, 10],
				[0, 10]
			],
			n: 200,
			sd: 1
		});
		expect(pts).toHaveLength(600);
		const mean = (label: number, key: 'x1' | 'x2') => {
			const g = pts.filter((p) => p.label === label);
			return g.reduce((s, p) => s + p[key], 0) / g.length;
		};
		expect(mean(1, 'x1')).toBeCloseTo(10, 0);
		expect(mean(2, 'x2')).toBeCloseTo(10, 0);
	});

	it('moons: balanced labels', () => {
		const pts = moons(2, { n: 30 });
		expect(pts.filter((p) => p.label === 0)).toHaveLength(30);
		expect(pts.filter((p) => p.label === 1)).toHaveLength(30);
	});

	it('seasonal series: consecutive dates, weekend and holiday effects visible', () => {
		const s = seasonalSeries(5, { days: 730, noise: 0, trend: 0, yearly: 0 });
		expect(s[0].date).toBe('2023-01-01');
		expect(s[1].date).toBe('2023-01-02');
		expect(s[365].date).toBe('2024-01-01');
		// 2023-01-07 is a Saturday, 2023-01-04 a Wednesday
		expect(s[6].y - s[3].y).toBeCloseTo(12, 9);
		// New Year 2023 is a Sunday: weekend + holiday
		expect(s[0].y).toBeCloseTo(100 + 12 - 25, 9);
	});
});

describe('fuel consumption', () => {
	it('is reproducible and split in half', async () => {
		const { fuelConsumption, SPEED_DOMAIN } = await import('./synthetic.ts');
		const pts = fuelConsumption();
		expect(pts).toEqual(fuelConsumption());
		expect(pts.filter((p) => p.set === 'test')).toHaveLength(15);
		for (const p of pts) {
			expect(p.speed).toBeGreaterThanOrEqual(SPEED_DOMAIN[0]);
			expect(p.speed).toBeLessThanOrEqual(SPEED_DOMAIN[1]);
		}
	});
});

describe('phone charging', () => {
	it('is reproducible, split in half and never above the plot', async () => {
		const { phoneCharging, CHARGE_TIME_DOMAIN, CHARGE_DOMAIN } = await import('./synthetic.ts');
		const pts = phoneCharging();
		expect(pts).toEqual(phoneCharging());
		expect(pts.filter((p) => p.set === 'test')).toHaveLength(15);
		for (const p of pts) {
			expect(p.minutes).toBeGreaterThanOrEqual(CHARGE_TIME_DOMAIN[0]);
			expect(p.minutes).toBeLessThanOrEqual(CHARGE_TIME_DOMAIN[1]);
			expect(p.charge).toBeGreaterThan(CHARGE_DOMAIN[0]);
			expect(p.charge).toBeLessThan(CHARGE_DOMAIN[1]);
		}
	});
	it('dayTemperatures: covers the day without gaps, sorted by hour, around the true curve', async () => {
		const { dayTemperatures, tempsTrain, tempsTest, tempTruth, HOUR_DOMAIN, TEMP_DOMAIN } =
			await import('./synthetic.ts');
		expect(dayTemperatures(61)).toEqual(tempsTrain);
		expect(tempsTrain).toHaveLength(30);
		expect(tempsTest).toHaveLength(40);
		for (const pts of [tempsTrain, tempsTest]) {
			const hours = [HOUR_DOMAIN[0], ...pts.map((p) => p.hour), HOUR_DOMAIN[1]];
			for (let i = 1; i < hours.length; i++) {
				expect(hours[i]).toBeGreaterThan(hours[i - 1]);
				expect(hours[i] - hours[i - 1]).toBeLessThan(1.5);
			}
			for (const p of pts) {
				expect(p.temp).toBeGreaterThan(TEMP_DOMAIN[0]);
				expect(p.temp).toBeLessThan(TEMP_DOMAIN[1]);
				expect(Math.abs(p.temp - tempTruth(p.hour))).toBeLessThan(4);
			}
		}
	});
});
