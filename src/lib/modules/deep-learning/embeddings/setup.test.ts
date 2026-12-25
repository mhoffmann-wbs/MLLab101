import { describe, expect, it } from 'vitest';
import { alignMap } from '#lib/ml/embedding.ts';
import {
	N,
	STEPS,
	UNIFORM_LOSS,
	algorithmStart,
	circleStart,
	counts,
	learnedPath,
	loss,
	nearestOf,
	observedShare,
	pairs,
	pathLoss
} from './setup.ts';

describe('embeddings setup', () => {
	it('has 114 dishes giving 1070 ordered pairs', () => {
		expect(pairs).toHaveLength(1070);
		expect(counts.reduce((s, r) => s + r.reduce((a, b) => a + b, 0), 0)).toBe(1070);
		expect(observedShare(0).reduce((s, v) => s + v, 0)).toBeCloseTo(1, 12);
	});

	it('the random start is about the uniform guess', () => {
		expect(algorithmStart).toHaveLength(N);
		expect(loss(algorithmStart)).toBeCloseTo(2.3932, 3);
		expect(UNIFORM_LOSS).toBeCloseTo(2.3979, 4);
	});

	it('the learned map reaches 1.7869 and puts the groups together', () => {
		const path = learnedPath();
		const l = pathLoss();
		expect(path).toHaveLength(STEPS + 1);
		expect(l[10]).toBeCloseTo(1.9541, 3);
		expect(l[50]).toBeCloseTo(1.7975, 3);
		expect(l[STEPS]).toBeCloseTo(1.7869, 3);
		const end = path[STEPS];
		expect(nearestOf(end, 7)[0]).toBe(8); // lettuce -> tomato
		expect(nearestOf(end, 5)[0]).toBe(6); // oats -> honey
		expect(nearestOf(end, 0)).toContain(2); // flour -> butter
	});

	it('the circle start is not solved, and aligning a map keeps its loss', () => {
		expect(loss(circleStart())).toBeGreaterThan(UNIFORM_LOSS - 0.5);
		const end = learnedPath()[STEPS];
		expect(loss(alignMap(end, circleStart()))).toBeCloseTo(loss(end), 9);
	});
});
