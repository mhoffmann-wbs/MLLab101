import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { fx, expectClose } from './testing.ts';
import {
	addCF,
	birch,
	birchPath,
	buildTree,
	fitsWithin,
	mergedRadius,
	pointCF,
	radiusOf,
	summarySpread,
	type SnapNode
} from './birch.ts';
import { FIRST_STRIKES, lightningStrikes, strikeCellOf, strikesCsv } from '#lib/data/clusters.ts';
import { adjustedRandIndex } from './kmeans.ts';

const canonical = (labels: number[]) => {
	const ids = new Map<number, number>();
	return labels.map((l) => (ids.has(l) ? ids.get(l)! : (ids.set(l, ids.size), ids.size - 1)));
};
type Shape = { n: number; child?: Shape[] };
const shape = (node: SnapNode): Shape[] =>
	node.entries.map((e) => ({ n: e.n, ...(e.child ? { child: shape(e.child) } : {}) }));

const strikes = lightningStrikes.map((p) => [p.x, p.y]);
const sets = [...fx.birch.sets, strikes];

describe('BIRCH', () => {
	it('the strikes CSV under static/data matches the data in the app', () => {
		expect(readFileSync('static/data/birch-strikes.csv', 'utf8')).toBe(strikesCsv());
	});

	fx.birch.cases.forEach((c) => {
		it(`set ${c.set}, threshold ${c.threshold}, branching factor ${c.branchingFactor}: same tree, centres and labels as sklearn`, () => {
			const X = sets[c.set];
			const r = birch(X, { threshold: c.threshold, branchingFactor: c.branchingFactor, k: 3 });
			expect(shape(r.tree.snapshot())).toEqual(c.tree);
			expect(r.summaries.map((s) => s.n)).toEqual(c.counts);
			// same arithmetic as sklearn, so the centres agree to the last bit
			expect(r.centres).toEqual(c.centres);
			if ('labels' in c) expect(canonical(r.labels)).toEqual(canonical(c.labels as number[]));
			else {
				const sizes = Array.from({ length: 3 }, (_, g) => r.labels.filter((l) => l === g).length);
				expect(sizes.sort((a, b) => a - b)).toEqual(
					[...(c as { groupSizes: number[] }).groupSizes].sort((a, b) => a - b)
				);
			}
		});
	});

	it('a CF adds up: centre, radius and spread from (N, LS, SS) equal the direct values', () => {
		const pts = [
			[1, 2],
			[3, 1],
			[2, 4],
			[0, 1]
		];
		const cf = pts.map(pointCF).reduce(addCF);
		expect(cf.n).toBe(4);
		expect(cf.ls).toEqual([6, 8]);
		expect(cf.ss).toBe(5 + 10 + 20 + 1);
		// mean (1.5, 2), squared distances 0.25 + 0, 2.25 + 1, 0.25 + 4, 2.25 + 1 → 11 / 4
		expectClose(radiusOf(cf), Math.sqrt(11 / 4), 1e-12);
		expectClose(summarySpread([cf]), 11, 1e-12);
		// two points merge into a radius of half their distance
		expectClose(mergedRadius(pointCF([0, 0]), pointCF([3, 4])), 2.5, 1e-12);
		expect(fitsWithin(pointCF([0, 0]), pointCF([3, 4]), 2.5)).toBe(true);
		expect(fitsWithin(pointCF([0, 0]), pointCF([3, 4]), 2.49)).toBe(false);
	});

	it('the path records every point, ends at the fitted tree and reports splits', () => {
		const opts = { threshold: 0.8, branchingFactor: 3 };
		const X = strikes.slice(0, FIRST_STRIKES);
		const path = birchPath(X, opts);
		expect(path).toHaveLength(FIRST_STRIKES + 1);
		const end = buildTree(X, opts);
		expect(path.at(-1)!.summaries.map((s) => s.centre)).toEqual(
			end.summaries().map((s) => s.centre)
		);
		for (const s of path.slice(1)) expect(s.summaries.reduce((a, b) => a + b.n, 0)).toBe(s.count);
		expect(path.some((s) => s.event?.split.length)).toBe(true);
		expect(path.at(-1)!.height).toBe(3);
	});

	// sklearn Birch(threshold=0.8, n_clusters=3) on the app's strikes
	it('strikes: the numbers in the text', () => {
		const first = strikes.slice(0, FIRST_STRIKES);
		expect(buildTree(first, { threshold: 0.8, branchingFactor: 50 }).summaries()).toHaveLength(9);
		// a branching factor of 3 sends one strike down the wrong branch: 10 summaries
		expect(buildTree(first, { threshold: 0.8, branchingFactor: 3 }).summaries()).toHaveLength(10);
		const r = birch(strikes, { threshold: 0.8, branchingFactor: 50, k: 3 });
		expect(r.centres).toHaveLength(22);
		expect(adjustedRandIndex(strikeCellOf, r.labels)).toBeGreaterThan(0.98);
	});
});
