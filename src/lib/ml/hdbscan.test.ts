import { describe, expect, it } from 'vitest';
import { densityFixes, densityGroups, pathFixes, pathFixGroups } from '#lib/data/clusters.ts';
import { hdbscan, levelAt, numpyArgsort } from './hdbscan.ts';
import { adjustedRandIndex } from './kmeans.ts';
import { expectClose, fx } from './testing.ts';

describe('numpyArgsort', () => {
	it('orders equal values exactly as np.argsort', () => {
		for (const c of fx.argsort) expect(numpyArgsort(c.v)).toEqual(c.order);
	});
});

describe('HDBSCAN', () => {
	fx.hdbscan.forEach((set, s) => {
		for (const c of set.cases)
			it(`set ${s}, min_cluster_size ${c.minClusterSize}, min_samples ${c.minSamples}: labels and condensed tree match sklearn`, () => {
				const r = hdbscan(set.X, c.minClusterSize, c.minSamples);
				expect(r.labels).toEqual(c.labels);
				expect(r.clusters.length).toBe(c.clusterRows.length + 1);
				for (const [parent, child, lambda, size] of c.clusterRows) {
					const k = r.clusters[child];
					expect(k.parent).toBe(parent);
					expect(k.size).toBe(size);
					expectClose(k.birth, lambda, 1e-12);
				}
			});
	});

	it('every point leaves the tree exactly once, and each cluster’s size adds up', () => {
		const r = hdbscan(fx.hdbscan[1].X, 5);
		for (const c of r.clusters) {
			const kids = c.children.reduce((s, ch) => s + r.clusters[ch].size, 0);
			expect(c.drops.length + kids).toBe(c.size);
		}
	});

	it('levels run from one cluster of everything to all points fallen out', () => {
		const r = hdbscan(fx.hdbscan[1].X, 5);
		expect(new Set(levelAt(r, 1e-9))).toEqual(new Set([0]));
		expect(new Set(levelAt(r, 1e9))).toEqual(new Set([-1]));
		// just past a cluster's birth its points are in it
		const c = r.clusters[r.selected[0]];
		const level = levelAt(r, c.birth * (1 + 1e-9));
		const inside = r.labels.flatMap((l, i) => (l === 0 ? [i] : []));
		expect(inside.some((i) => level[i] === c.id)).toBe(true);
	});

	it('finds the three groups of different density that no single ε finds', () => {
		// sklearn HDBSCAN(min_cluster_size=5): 3 clusters, 9 noise, ARI 0.976 (best single ε 0.849)
		const r = hdbscan(
			densityFixes.map((p) => [p.x, p.y]),
			5
		);
		expect(r.selected.length).toBe(3);
		expect(r.labels.filter((l) => l < 0).length).toBe(9);
		expect(adjustedRandIndex(densityGroups, r.labels)).toBeCloseTo(0.976, 3);
		// the hierarchy holds the single-ε answers too: at ε = 0.08 the meadow has fallen out
		const meadow = densityGroups.flatMap((g, i) => (g === 2 ? [i] : []));
		const level = levelAt(r, 1 / 0.08);
		expect(meadow.filter((i) => level[i] >= 0).length).toBeLessThan(10);
	});

	it('separates the two paths', () => {
		const r = hdbscan(
			pathFixes.map((p) => [p.x, p.y]),
			4
		);
		expect(adjustedRandIndex(pathFixGroups, r.labels)).toBeGreaterThan(0.8);
	});
});
