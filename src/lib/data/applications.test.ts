import { describe, expect, it } from 'vitest';
import { applicationSplit, loanApplications, trueLogOdds } from './applications.ts';

describe('loan applications', () => {
	const apps = loanApplications();
	const rate = (a: typeof apps) => a.filter((x) => x.repaid).length / a.length;
	const byGroup = (g: 0 | 1) => apps.filter((a) => a.group === g);

	it('is seeded and split 240 / 120', () => {
		expect(loanApplications()).toEqual(apps);
		const { train, test } = applicationSplit(apps);
		expect([train.length, test.length]).toEqual([240, 120]);
	});

	it('group B has a lower base rate and lives mostly in districts 3–4', () => {
		expect(rate(byGroup(0)) - rate(byGroup(1))).toBeGreaterThan(0.1);
		const share34 = (g: 0 | 1) =>
			byGroup(g).filter((a) => a.district >= 3).length / byGroup(g).length;
		expect(share34(1)).toBeGreaterThan(0.6);
		expect(share34(0)).toBeLessThan(0.35);
	});

	it('age and years in job move together; years never exceed age − 20', () => {
		for (const a of apps) expect(a.yearsInJob).toBeLessThanOrEqual(a.age - 20);
		const n = apps.length;
		const mx = apps.reduce((s, a) => s + a.age, 0) / n;
		const my = apps.reduce((s, a) => s + a.yearsInJob, 0) / n;
		let c = 0;
		let vx = 0;
		let vy = 0;
		for (const a of apps) {
			c += (a.age - mx) * (a.yearsInJob - my);
			vx += (a.age - mx) ** 2;
			vy += (a.yearsInJob - my) ** 2;
		}
		expect(c / Math.sqrt(vx * vy)).toBeGreaterThan(0.6);
	});

	it('the outcome depends on income, debt and years only', () => {
		const a = { income: 50, debtRatio: 20, yearsInJob: 5 };
		expect(trueLogOdds({ ...a, income: 70 })).toBeGreaterThan(trueLogOdds(a));
		expect(trueLogOdds({ ...a, debtRatio: 24 })).toBe(trueLogOdds(a));
		expect(trueLogOdds({ ...a, debtRatio: 45 })).toBeLessThan(trueLogOdds(a));
		expect(new Set(apps.map((x) => x.code)).size).toBeGreaterThan(340);
	});
});
