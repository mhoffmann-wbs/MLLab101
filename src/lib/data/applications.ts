import type { Matrix } from '#lib/ml/linalg.ts';
import { createRng } from '#lib/ml/rng.ts';

/**
 * Past loan applications of a small bank, for the explainability & fairness chapter. Every
 * module explains a model of `repaid` on the six feature columns.
 *
 * What is built in, so the modules have something to find:
 * - `income` and `debtRatio` drive repayment (income saturates, debt only hurts above 25 %),
 *   `yearsInJob` helps a little;
 * - `age` has no effect of its own but grows with `yearsInJob` (a correlated pair, and
 *   combinations like 23 years old with 15 years in the job do not exist);
 * - `code` (the application number) is pure noise with almost every value distinct;
 * - `group` (A = 0, B = 1) is not a model feature. Group B earns less on average, so its base
 *   rate of repayment is lower, and it lives mostly in districts 3–4, so `district` is a
 *   proxy for the group although it has no effect of its own.
 */
export interface Application {
	/** Yearly income in k€. */
	income: number;
	/** Share of income already going to debt, in %. */
	debtRatio: number;
	yearsInJob: number;
	age: number;
	district: 1 | 2 | 3 | 4;
	/** Application number. */
	code: number;
	group: 0 | 1;
	repaid: 0 | 1;
}

export const APPLICATION_FEATURES = [
	'income',
	'debtRatio',
	'yearsInJob',
	'age',
	'district',
	'code'
] as const;
export type ApplicationFeature = (typeof APPLICATION_FEATURES)[number];

const DISTRICT_SHARES: Record<0 | 1, number[]> = {
	0: [0.4, 0.35, 0.15, 0.1],
	1: [0.1, 0.15, 0.35, 0.4]
};

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** The log-odds of repayment the data is drawn from (the model never sees it). */
export function trueLogOdds(a: Pick<Application, 'income' | 'debtRatio' | 'yearsInJob'>): number {
	return (
		0.9 +
		2.2 * Math.tanh((a.income - 38) / 14) -
		0.1 * Math.max(0, a.debtRatio - 25) +
		0.08 * Math.min(a.yearsInJob, 10)
	);
}

export function loanApplications(seed = 2412, n = 360): Application[] {
	const rng = createRng(seed);
	return Array.from({ length: n }, () => {
		const group: 0 | 1 = rng.next() < 0.4 ? 1 : 0;
		let u = rng.next();
		let d = 0;
		while (d < 3 && u >= DISTRICT_SHARES[group][d]) u -= DISTRICT_SHARES[group][d++];
		const district = (d + 1) as Application['district'];
		const age = 21 + Math.floor(rng.next() * 44);
		const yearsInJob = Math.round((age - 20) * (0.15 + 0.6 * rng.next()));
		const income = Math.round(clamp(rng.normal(36 + 0.6 * yearsInJob - 7 * group, 9), 18, 95));
		const debtRatio = Math.round(clamp(rng.normal(26, 11), 0, 65));
		const code = 1000 + Math.floor(rng.next() * 9000);
		const z = trueLogOdds({ income, debtRatio, yearsInJob });
		const repaid: 0 | 1 = rng.next() < 1 / (1 + Math.exp(-z)) ? 1 : 0;
		return { income, debtRatio, yearsInJob, age, district, code, group, repaid };
	});
}

/** The first `APPLICATION_TRAIN_SIZE` applications train the model, the rest test it. */
export const APPLICATION_TRAIN_SIZE = 240;

export function applicationMatrix(apps: Application[]): { X: Matrix; y: number[] } {
	return {
		X: apps.map((a) => APPLICATION_FEATURES.map((f) => a[f])),
		y: apps.map((a) => a.repaid)
	};
}

export function applicationSplit(apps = loanApplications()) {
	return {
		train: apps.slice(0, APPLICATION_TRAIN_SIZE),
		test: apps.slice(APPLICATION_TRAIN_SIZE)
	};
}
