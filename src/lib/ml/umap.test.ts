import { describe, expect, it } from 'vitest';
import digits from '#lib/data/digits.json';
import { fitPca, pcaTransform } from './pca.ts';
import { createRng } from './rng.ts';
import { nearestNeighbourAgreement, unflatMap } from './tsne.ts';
import { expectClose, fx } from './testing.ts';
import {
	findAB,
	fuzzyGraph,
	nearestNeighbours,
	pcaStart,
	smoothKnnDist,
	UmapRunner
} from './umap.ts';

const u = { ...fx.umap, X: [] as number[][] };
// The fixture's 80 digits: the first 8 of each class in digits.json
for (let c = 0; c < 10; c++)
	u.X.push(...digits.images.filter((_, i) => digits.labels[i] === c).slice(0, 8));
const closeAll = (a: ArrayLike<number>, b: ArrayLike<number>, rel: number, abs: number) => {
	expect(a.length).toBe(b.length);
	for (let i = 0; i < a.length; i++) expectClose(a[i], b[i], rel, abs);
};

describe('UMAP graph (umap-learn fuzzy_simplicial_set)', () => {
	it('exact nearest neighbours, itself first, as sklearn NearestNeighbors', () => {
		const { indices, dists } = nearestNeighbours(u.X, u.k);
		dists.forEach((d, i) => closeAll(d, u.dists[i], 1e-12, 1e-9));
		// Same neighbours; among equal distances (one tie here) the order is arbitrary
		indices.forEach((r, i) => {
			expect(r[0]).toBe(i);
			expect([...r].sort((a, b) => a - b)).toEqual([...u.indices[i]].sort((a, b) => a - b));
		});
	});

	it('ρ and σ match smooth_knn_dist (float32 there)', () => {
		const { sigma, rho } = smoothKnnDist(u.dists, u.k);
		closeAll(rho, u.rho, 1e-6, 1e-6);
		closeAll(sigma, u.sigma, 1e-4, 1e-6);
	});

	it('the fuzzy union matches the graph edge by edge', () => {
		const g = fuzzyGraph(u.X, u.k);
		expect(g.head.length).toBe(u.graph.length);
		u.graph.forEach(([i, j, w], e) => {
			expect([g.head[e], g.tail[e]]).toEqual([i, j]);
			expectClose(g.weight[e], w, 1e-4, 1e-6);
		});
	});
});

describe('UMAP map similarity 1 / (1 + a d^2b)', () => {
	it('a and b match find_ab_params', () => {
		for (const { minDist, a, b } of u.ab) {
			const fit = findAB(minDist);
			expectClose(fit.a, a, 1e-5);
			expectClose(fit.b, b, 1e-5);
		}
	});
});

describe('UMAP layout on all 600 digits', () => {
	const X = digits.images;
	const labels = digits.labels;
	const pcaMap = pcaTransform(fitPca(X), X, 2);
	for (const run of u.runs)
		it(`n_neighbors ${run.nNeighbors}, min_dist ${run.minDist}: neighbour agreement like umap-learn`, () => {
			const graph = fuzzyGraph(X, run.nNeighbors);
			const runner = new UmapRunner(graph, pcaStart(pcaMap, createRng(0)), {
				minDist: run.minDist,
				seed: 0
			});
			runner.step(runner.nEpochs);
			expect(runner.done).toBe(true);
			const agree = nearestNeighbourAgreement(unflatMap(runner.Y), labels);
			const ref = run.agreement.reduce((s, v) => s + v, 0) / run.agreement.length;
			// umap-learn's own runs (three seeds) vary by about ±0.015
			expect(Math.abs(agree - ref)).toBeLessThan(0.04);
		}, 20000);
});
