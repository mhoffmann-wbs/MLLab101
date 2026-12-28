import { describe, expect, it } from 'vitest';
import { eigSym } from './eigen.ts';
import { clusterDistance, linkage, type Linkage } from './hierarchical.ts';
import { adjustedRandIndex } from './kmeans.ts';
import { climb, climbFrames, estimateBandwidth, meanShift } from './meanShift.ts';
import { createRng } from './rng.ts';
import { components, knnAffinity, spectralClustering, spectralEmbedding } from './spectral.ts';
import { expectClose, fx } from './testing.ts';

describe('eigSym', () => {
	it('decomposes a random symmetric matrix: A·v = λ·v, orthonormal vectors, ascending values', () => {
		const rng = createRng(3);
		const n = 9;
		const B = Array.from({ length: n }, () => Array.from({ length: n }, () => rng.normal()));
		const A = B.map((r, i) => r.map((_, j) => B[i][j] + B[j][i]));
		const { values, vectors } = eigSym(A);
		for (let i = 1; i < n; i++) expect(values[i]).toBeGreaterThanOrEqual(values[i - 1]);
		vectors.forEach((v, k) => {
			A.forEach((row, i) => {
				const av = row.reduce((s, a, j) => s + a * v[j], 0);
				expectClose(av, values[k] * v[i], 0, 1e-10);
			});
			vectors.forEach((w, l) =>
				expectClose(
					v.reduce((s, x, i) => s + x * w[i], 0),
					k === l ? 1 : 0,
					0,
					1e-12
				)
			);
		});
	});

	it('handles repeated eigenvalues (identity, block diagonal)', () => {
		const { values } = eigSym([
			[2, 0, 0],
			[0, 2, 0],
			[0, 0, 5]
		]);
		values.forEach((v, i) => expectClose(v, [2, 2, 5][i], 0, 1e-12));
	});
});

describe('linkage (Lance–Williams) equals the definition', () => {
	/** The slow textbook version: recompute every cluster distance from the member lists. */
	function naive(X: number[][], method: Linkage) {
		const n = X.length;
		const members = new Map<number, number[]>(X.map((_, i) => [i, [i]]));
		const merges: { a: number; b: number; distance: number }[] = [];
		for (let step = 0; step < n - 1; step++) {
			const ids = [...members.keys()].sort((u, v) => u - v);
			let best = { a: 0, b: 0, distance: Infinity };
			for (let u = 0; u < ids.length; u++)
				for (let v = u + 1; v < ids.length; v++) {
					const d = clusterDistance(X, members.get(ids[u])!, members.get(ids[v])!, method);
					if (d < best.distance) best = { a: ids[u], b: ids[v], distance: d };
				}
			members.set(n + step, [...members.get(best.a)!, ...members.get(best.b)!]);
			members.delete(best.a);
			members.delete(best.b);
			merges.push(best);
		}
		return merges;
	}
	const rng = createRng(11);
	const X = Array.from({ length: 30 }, () => [rng.next() * 10, rng.next() * 10]);
	for (const method of ['single', 'complete', 'average', 'ward'] as Linkage[])
		it(method, () => {
			const fast = linkage(X, method);
			naive(X, method).forEach((m, i) => {
				expect([fast[i].a, fast[i].b]).toEqual([m.a, m.b]);
				expectClose(fast[i].distance, m.distance, 1e-12);
			});
		});
});

describe('mean shift', () => {
	const { X, cases, estimate } = fx.meanShift;
	for (const c of cases)
		it(`matches sklearn MeanShift (bandwidth ${c.bandwidth})`, () => {
			const r = meanShift(X, c.bandwidth);
			expect(r.centers.length).toBe(c.centers.length);
			r.centers.forEach((p, i) => p.forEach((v, j) => expectClose(v, c.centers[i][j], 1e-12)));
			expect(r.labels).toEqual(c.labels);
		});

	it('estimate_bandwidth', () => {
		for (const [q, v] of Object.entries(estimate))
			expectClose(estimateBandwidth(X, Number(q)), v, 1e-12);
	});

	it('a window climbs uphill and stops; frames hold finished windows in place', () => {
		const c = climb(X, [0, 0], 1.5);
		expect(c.path.length).toBeGreaterThan(2);
		const frames = climbFrames([c, climb(X, X[0], 1.5)]);
		expect(frames.length).toBe(Math.max(c.path.length, climb(X, X[0], 1.5).path.length));
		expect(frames.at(-1)![0]).toEqual(c.path.at(-1));
	});
});

describe('spectral clustering', () => {
	const { X, affinity8, embedding3, cases } = fx.spectral;
	it('k-nearest-neighbour affinity as in sklearn', () => {
		expect(knnAffinity(X, 8)).toEqual(affinity8);
		expect(components(affinity8)).toBe(1);
	});

	it('embedding matches spectral_embedding(drop_first=False)', () => {
		const { embedding, values } = spectralEmbedding(affinity8, 3);
		expectClose(values[0], 0, 0, 1e-10);
		embedding.forEach((comp, c) =>
			comp.forEach((v, i) => expectClose(v, embedding3[c][i], 0, 1e-6))
		);
	});

	for (const c of cases)
		it(`same partition as sklearn (k = ${c.k}, ${c.nNeighbors} neighbours)`, () => {
			const { labels } = spectralClustering(X, c.k, { nNeighbors: c.nNeighbors });
			expectClose(adjustedRandIndex(labels, c.labels), 1, 1e-12);
		});
});
