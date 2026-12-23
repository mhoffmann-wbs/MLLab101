import { describe, expect, it } from 'vitest';
import { shellsTest, shellsTrain } from './shells.ts';
import { fitGaussianNB, fitQDA, gaussianNLL, gaussianProba, qdaProba } from '#lib/ml/naiveBayes.ts';
import type { LabeledPoint } from '#lib/ml/types.ts';

const X = shellsTrain.map((p) => [p.x1, p.x2]);
const y = shellsTrain.map((p) => p.label);
const acc = (f: (p: LabeledPoint) => number[], D: LabeledPoint[]) =>
	D.filter((p) => (f(p)[1] >= 0.5 ? 1 : 0) === p.label).length / D.length;

describe('shells (numbers quoted in the naive Bayes text)', () => {
	it('has 25 + 25 training and 20 + 20 test shells', () => {
		expect(shellsTrain).toHaveLength(50);
		expect(shellsTest).toHaveLength(40);
		expect(y.filter((c) => c === 1)).toHaveLength(25);
	});
	it('length alone: 68 % of the training shells', () => {
		const m = fitGaussianNB(
			shellsTrain.map((p) => [p.x1]),
			y
		);
		expect(acc((p) => gaussianProba(m, [p.x1]), shellsTrain)).toBeCloseTo(0.68, 10);
	});
	it('naive Bayes: 96 % training, 90 % test, misses only small cockles', () => {
		const m = fitGaussianNB(X, y);
		const f = (p: LabeledPoint) => gaussianProba(m, [p.x1, p.x2]);
		expect(acc(f, shellsTrain)).toBeCloseTo(0.96, 10);
		expect(acc(f, shellsTest)).toBeCloseTo(0.9, 10);
		const missed = shellsTest.filter((p) => (f(p)[1] >= 0.5 ? 1 : 0) !== p.label);
		expect(missed.every((p) => p.label === 0 && p.x1 < 35)).toBe(true);
		expect(gaussianNLL(m, X, y)).toBeCloseTo(6.54, 2);
	});
	it('QDA keeps the tilt: 100 % on both, correlation 0.94 within cockles', () => {
		const q = fitQDA(X, y);
		const f = (p: LabeledPoint) => qdaProba(q, [p.x1, p.x2]);
		expect(acc(f, shellsTrain)).toBe(1);
		expect(acc(f, shellsTest)).toBe(1);
		const [[a, b], [, c]] = q.covariances[0];
		expect(b / Math.sqrt(a * c)).toBeCloseTo(0.94, 2);
	});
});
