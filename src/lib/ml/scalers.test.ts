import { describe, expect, it } from 'vitest';
import { householdIncomes } from '#lib/data/features.ts';
import {
	fitMinMax,
	fitPower,
	fitQuantile,
	fitRobust,
	fitStandard,
	normalPpf,
	percentile,
	powerLambda
} from './scalers.ts';
import { expectClose, fx } from './testing.ts';

const S = fx.scalers;
const byName = (name: string) => {
	const c = S.cases.find((c) => c.name === name);
	if (!c) throw new Error(name);
	return c;
};
const fitted = {
	standard: () => fitStandard(S.x),
	minmax: () => fitMinMax(S.x),
	robust: () => fitRobust(S.x),
	robust1090: () => fitRobust(S.x, [10, 90]),
	quantileUniform: () => fitQuantile(S.x),
	quantileNormal: () => fitQuantile(S.x, { output: 'normal' }),
	quantileUniform10: () => fitQuantile(S.x, { nQuantiles: 10 }),
	quantileNormal25: () => fitQuantile(S.x, { output: 'normal', nQuantiles: 25 }),
	yeoJohnson: () => fitPower(S.x),
	boxCox: () => fitPower(S.x, { method: 'box-cox' })
};

describe('helpers', () => {
	it('percentile matches numpy (linear)', () => {
		S.percentiles.q.forEach((q, i) => expectClose(percentile(S.x, q), S.percentiles.v[i], 1e-14));
	});
	it('normalPpf matches scipy', () => {
		S.ppf.p.forEach((p, i) => expectClose(normalPpf(p), S.ppf.v[i], 1e-14));
	});
});

describe('scalers match scikit-learn', () => {
	for (const [name, fit] of Object.entries(fitted)) {
		it(name, () => {
			const c = byName(name);
			const m = fit();
			// Power transforms depend on the optimiser's λ, the rest is exact
			const rel = m.kind === 'power' ? 1e-6 : 1e-12;
			S.x.forEach((v, i) => expectClose(m.transform(v), c.Z[i], rel, 1e-9));
			S.xNew.forEach((v, i) => expectClose(m.transform(v), c.Znew[i], rel, 1e-9));
			if ('lambda' in c) expectClose((m as { lambda: number }).lambda, c.lambda as number, 1e-6);
		});
	}
	it('Yeo–Johnson on negative and positive values', () => {
		const m = fitPower(S.mixed.x);
		expectClose(m.lambda, S.mixed.lambda, 1e-6);
		S.mixed.x.forEach((v, i) => expectClose(m.transform(v), S.mixed.Z[i], 1e-6, 1e-9));
	});
	it('Box–Cox refuses non-positive data', () => {
		expect(() => fitPower([1, 0, 2], { method: 'box-cox' })).toThrow();
	});
});

describe('household incomes', () => {
	it('are right-skewed and the scalers behave as the text says', () => {
		const x = householdIncomes();
		expect(x).toHaveLength(57);
		const mean = x.reduce((a, b) => a + b, 0) / x.length;
		expect(mean).toBeGreaterThan(percentile(x, 50));
		// The fitted λ is negative: the power transform compresses the right tail
		expect(powerLambda(x, 'yeo-johnson')).toBeLessThan(0);
	});
});
