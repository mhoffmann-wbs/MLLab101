import { describe, expect, it } from 'vitest';
import { knnRegressLoo } from './features.ts';
import {
	chebyshev,
	cosineDistance,
	distance,
	manhattan,
	metricFn,
	minkowski,
	type Metric
} from './knn.ts';
import { expectClose, fx } from './testing.ts';

const F = fx.distances;
const fnOf = (c: (typeof F.cases)[number]) => metricFn(c.metric as Metric, c.p ?? undefined);

describe('distance measures', () => {
	it('match sklearn pairwise_distances for every metric', () => {
		for (const c of F.cases) {
			const d = fnOf(c);
			F.queries.forEach((q, i) =>
				F.X.forEach((row, j) => expectClose(d(q, row), c.D[i][j], 1e-12, 1e-12))
			);
		}
	});

	it('leave-one-out KNN regression matches cross_val_predict under every metric', () => {
		for (const c of F.cases) {
			const { pred } = knnRegressLoo(F.X, F.y, F.k, fnOf(c));
			pred.forEach((v, i) => expectClose(v, c.looPred[i], 1e-12, 1e-12));
		}
	});

	it('Minkowski is Manhattan at p = 1, Euclidean at p = 2 and tends to Chebyshev', () => {
		const a = [0.3, -1.2, 2];
		const b = [1.1, 0.4, -0.5];
		expect(minkowski(1)(a, b)).toBe(manhattan(a, b));
		expect(minkowski(2)(a, b)).toBe(distance(a, b));
		expect(minkowski(Infinity)(a, b)).toBe(chebyshev(a, b));
		expectClose(minkowski(200)(a, b), chebyshev(a, b), 1e-2);
		expect(manhattan(a, b)).toBeGreaterThan(distance(a, b));
		expect(distance(a, b)).toBeGreaterThan(chebyshev(a, b));
	});

	it('cosine ignores length and treats a zero row as unrelated', () => {
		expectClose(cosineDistance([1, 2], [3, 6]), 0, 0, 1e-15);
		expectClose(cosineDistance([1, 0], [-2, 0]), 2, 1e-15);
		expect(cosineDistance([0, 0], [1, 2])).toBe(1);
	});
});
