import { describe, expect, it } from 'vitest';
import { fx, expectClose } from './testing.ts';
import {
	bisect,
	bisectingKMeans,
	centre,
	convexHull,
	firstSplits,
	leafGroups,
	rootTree,
	segmentReaches,
	splitByLine,
	spread,
	totalSpread,
	treeLabels,
	withoutLastSplit,
	withSplit
} from './bisecting.ts';
import { roadHouses, roadTownOf, settlementHouses } from '#lib/data/clusters.ts';
import { adjustedRandIndex } from './kmeans.ts';
import { cutTree, linkage } from './hierarchical.ts';

const canonical = (labels: number[]) => {
	const ids = new Map<number, number>();
	return labels.map((l) => (ids.has(l) ? ids.get(l)! : (ids.set(l, ids.size), ids.size - 1)));
};

describe('bisecting k-means', () => {
	fx.bisecting.forEach((c, set) => {
		it(`data set ${set}: labels and inertia match sklearn BisectingKMeans for 2–6 clusters`, () => {
			const tree = bisectingKMeans(c.X, 5);
			for (const [k, want] of Object.entries(c.k)) {
				const t = firstSplits(tree, Number(k) - 1);
				expect(treeLabels(t, c.X.length)).toEqual(canonical(want.labels));
				expectClose(totalSpread(t), want.inertia, 1e-9);
			}
		});
	});

	// sklearn BisectingKMeans(n_clusters=k, n_init=50, random_state=0) on the 40 houses
	const X = settlementHouses.map((h) => [h.x, h.y]);
	const tree = bisectingKMeans(X, 7);
	it('settlements: inertia for 2–8 clusters matches sklearn', () => {
		const want = [
			250.00055038363172, 151.45066078431373, 65.40492875816994, 52.26081111111112,
			37.86351111111111, 26.235741666666673, 21.616967063492066
		];
		want.forEach((w, s) => expectClose(totalSpread(firstSplits(tree, s + 1)), w, 1e-12));
	});
	it('settlements: the first split cuts the map into west and east, the river in two', () => {
		const want3 = [
			0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2,
			2, 2, 2, 2, 2, 2, 2, 1, 2
		];
		expect(treeLabels(firstSplits(tree, 2), X.length)).toEqual(canonical(want3));
		// cutting off the river is the natural first idea, but it lowers the spread less
		const river = splitByLine(X, tree.nodes[0].members, [0, 5.5], [10, 5.5]);
		expect(river.left).toEqual(X.map((_, i) => i).slice(0, 14));
		expect(462.17727 - river.drop).toBeCloseTo(268.9501, 4);
		expect(river.drop).toBeLessThan(tree.nodes[0].spread - totalSpread(firstSplits(tree, 1)));
	});
	it('a split lowers the spread by |A||B|/(|A|+|B|) times the squared distance of the centres', () => {
		const cut = bisect(X, tree.nodes[0].members);
		const [a, b] = [centre(X, cut.left), centre(X, cut.right)];
		const [na, nb] = [cut.left.length, cut.right.length];
		const d2 = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
		expectClose(cut.drop, ((na * nb) / (na + nb)) * d2, 1e-12);
	});
	it('no line through the group splits it better than bisect', () => {
		const members = tree.nodes[0].members;
		const best = bisect(X, members).drop;
		for (let t = 0; t < 180; t += 3) {
			const [c, s] = [Math.cos((t * Math.PI) / 180), Math.sin((t * Math.PI) / 180)];
			for (let o = -2; o <= 12; o += 0.25) {
				const p: [number, number] = [5 + o * -s, 4.5 + o * c];
				const cut = splitByLine(X, members, p, [p[0] + c, p[1] + s]);
				if (cut.left.length && cut.right.length) expect(cut.drop).toBeLessThanOrEqual(best + 1e-9);
			}
		}
	});
	it('the spread of a group is never below the spreads of its halves, so the tree has no inversions', () => {
		tree.nodes.forEach((nd) => {
			if (nd.children)
				for (const c of nd.children) expect(tree.nodes[c].spread).toBeLessThanOrEqual(nd.spread);
		});
	});
	it('a segment reaches into a group when it meets its convex hull', () => {
		const sq = [
			[0, 0],
			[2, 0],
			[2, 2],
			[0, 2],
			[1, 1]
		];
		expect(convexHull(sq.map(([a, b]) => [a, b] as const))).toEqual([
			[0, 0],
			[2, 0],
			[2, 2],
			[0, 2]
		]);
		const all = [0, 1, 2, 3, 4];
		expect(segmentReaches(sq, all, [0.5, 0.5], [1, 1.5])).toBe(true); // inside
		expect(segmentReaches(sq, all, [-1, 1], [3, 1])).toBe(true); // straight through
		expect(segmentReaches(sq, all, [-1, 1], [-0.1, 1])).toBe(false); // stops short
		expect(segmentReaches(sq, all, [-1, -1], [3, -0.5])).toBe(false); // passes by
		expect(segmentReaches(sq, [0, 2], [0, 2], [2, 0])).toBe(true); // two points: crossing
		expect(segmentReaches(sq, [0, 2], [1, 0], [2, 0])).toBe(false);
		expect(segmentReaches(sq, [4], [0, 0], [2, 2])).toBe(false); // a single house
	});
	it('after a split, a segment along the gap reaches into neither half', () => {
		const t1 = withSplit(
			X,
			rootTree(X),
			0,
			splitByLine(
				X,
				X.map((_, i) => i),
				[0, 5.5],
				[10, 5.5]
			)
		);
		const [river, south] = [t1.nodes[1].members, t1.nodes[2].members];
		expect(segmentReaches(X, river, [1, 5.5], [9, 5.5])).toBe(false);
		expect(segmentReaches(X, south, [1, 5.5], [9, 5.5])).toBe(false);
		// a long vertical segment reaches into both, a short one into the south only
		expect(segmentReaches(X, river, [5, 0.2], [5, 8.5])).toBe(true);
		expect(segmentReaches(X, south, [5, 0.2], [5, 8.5])).toBe(true);
		expect(segmentReaches(X, river, [5, 0.2], [5, 5])).toBe(false);
		expect(segmentReaches(X, south, [5, 0.2], [5, 5])).toBe(true);
	});
	it('splits by hand can be undone', () => {
		const t0 = rootTree(X);
		const t1 = withSplit(X, t0, 0, splitByLine(X, t0.nodes[0].members, [0, 5.5], [10, 5.5]));
		const t2 = withSplit(X, t1, 2, splitByLine(X, t1.nodes[2].members, [5, 0], [5, 5]));
		expect(leafGroups(t2)).toEqual([1, 3, 4]);
		expect(withoutLastSplit(t2)).toEqual(t1);
		expect(withoutLastSplit(t1)).toEqual(t0);
		// river | town | hamlet: the settlements, with less spread than bisecting k-means at 3
		expect(totalSpread(t2)).toBeLessThan(totalSpread(firstSplits(tree, 2)));
		expectClose(spread(X, t0.nodes[0].members), t0.nodes[0].spread);
	});
});

describe('bisecting k-means on two towns joined by a road', () => {
	const X = roadHouses.map((h) => [h.x, h.y]);
	const n = X.length;
	const tree = bisectingKMeans(X, 3);
	it('inertia for 2–4 groups and the labels for 2 match sklearn (n_init=50)', () => {
		[46.409875, 32.21364833333334, 21.479467083333336].forEach((w, s) =>
			expectClose(totalSpread(firstSplits(tree, s + 1)), w, 1e-12)
		);
		const want2 = [...new Array(16).fill(1), ...new Array(16).fill(0), 1, 1, 1, 1, 0, 0, 0, 0];
		expect(treeLabels(firstSplits(tree, 1), n)).toEqual(canonical(want2));
		expect(adjustedRandIndex(roadTownOf, treeLabels(firstSplits(tree, 1), n))).toBe(1);
	});
	it('bottom-up linkages give the whole road to one town; single linkage chains through it', () => {
		for (const m of ['complete', 'average', 'ward'] as const) {
			const labels = cutTree(linkage(X, m), n, 2);
			const road = labels.slice(32);
			expect(new Set(road).size).toBe(1);
			expect(labels.filter((l) => l === road[0]).length).toBe(24);
		}
		const single = cutTree(linkage(X, 'single'), n, 2);
		expect(single.filter((l) => l === 1).length).toBe(1);
	});
});
