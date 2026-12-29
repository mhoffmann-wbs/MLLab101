import { describe, expect, it } from 'vitest';
import digits from '#lib/data/digits.json';
import { fitPca, pcaTransform } from './pca.ts';
import { createRng } from './rng.ts';
import { nearestNeighbourAgreement, unflatMap } from './tsne.ts';
import { expectClose, fx } from './testing.ts';
import {
	bestScale,
	crossEntropy,
	directedWeights,
	findAB,
	fuzzyGraph,
	mapStart,
	nearestNeighbours,
	pcaStart,
	randomUmapStart,
	smoothKnnDist,
	umapPath,
	UmapRunner,
	weightMatrix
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

describe('UMAP module: 24 digits, the cross-entropy of any map', () => {
	const h = fx.umapHand;
	// The first 8 ones, fours and eights in digits.json, as the module picks them
	const X = [1, 4, 8].flatMap((c) =>
		digits.images.filter((_, i) => digits.labels[i] === c).slice(0, 8)
	);
	const map = Float64Array.from(h.map.flat());

	it('the graph with n_neighbors 5 matches umap-learn edge by edge', () => {
		const W = weightMatrix(fuzzyGraph(X, 5));
		const n = X.length;
		let edges = 0;
		for (const v of W) if (v > 0) edges++;
		expect(edges).toBe(h.graph5.length);
		for (const [i, j, w] of h.graph5) expectClose(W[i * n + j], w, 1e-4, 1e-6);
	});

	it('directed weights: nearest gets 1, they sum to log2 k', () => {
		const g = fuzzyGraph(X, 5);
		for (let i = 0; i < X.length; i++) {
			const dw = directedWeights(g, i);
			expect(dw).toHaveLength(4);
			expect(dw[0].w).toBe(1);
			expectClose(
				dw.reduce((s, e) => s + e.w, 0),
				Math.log2(5),
				1e-4
			);
		}
	});

	for (const c of h.cases)
		it(`n_neighbors ${c.k}, min_dist ${c.minDist}: cross-entropy and best size as in NumPy`, () => {
			const W = weightMatrix(fuzzyGraph(X, c.k));
			const { a, b } = findAB(c.minDist);
			expectClose(crossEntropy(W, map, a, b), c.ce, 1e-5);
			const best = bestScale(W, map, a, b);
			expectClose(best.ce, c.bestCe, 1e-5);
			expectClose(best.scale, c.bestScale, 1e-3);
		});

	for (const c of h.cases.filter((c) => c.minDist === 0.1))
		it(`n_neighbors ${c.k}: our runs from random starts score like umap-learn's`, () => {
			const g = fuzzyGraph(X, c.k);
			const W = weightMatrix(g);
			const { a, b } = findAB(c.minDist);
			const ours = [0, 1, 2, 3, 4].map((seed) => {
				const r = new UmapRunner(g, randomUmapStart(X.length, createRng(seed)), {
					minDist: c.minDist,
					seed
				});
				r.step(r.nEpochs);
				return crossEntropy(W, r.Y, a, b);
			});
			const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
			// umap-learn's runs spread by about ±2 around their mean; the map from a grid is 3–4× worse
			expect(Math.abs(mean(ours) - mean(c.umapCe))).toBeLessThan(4);
			expect(Math.min(...ours)).toBeLessThan(c.bestCe / 2);
		});

	it('a start from your map is stretched to [0, 10] on both axes; the path ends at the full run', () => {
		const start = mapStart(map);
		for (const d of [0, 1]) {
			const axis = Array.from({ length: X.length }, (_, i) => start[2 * i + d]);
			expect(Math.min(...axis)).toBe(0);
			expect(Math.max(...axis)).toBeCloseTo(10, 12);
		}
		const g = fuzzyGraph(X, 5);
		const path = umapPath(g, start, { seed: 3 }, 7);
		expect(path[0].epoch).toBe(0);
		expect(path.at(-1)!.epoch).toBe(500);
		const r = new UmapRunner(g, start, { seed: 3 });
		r.step(500);
		expect(Array.from(path.at(-1)!.Y)).toEqual(Array.from(r.Y));
	});
});
