import type { Matrix } from './linalg.ts';

/**
 * Divisive (top-down) clustering by bisecting k-means, as sklearn's
 * `BisectingKMeans(bisecting_strategy="biggest_inertia")`: start with one group, and again and
 * again split the group with the largest spread into two by 2-means.
 *
 * sklearn runs Lloyd's algorithm from `n_init` random starts for every split. Here each split is
 * the best 2-means split itself: in two dimensions the two groups of any optimal split lie on
 * either side of a straight line (the perpendicular bisector of their centres), so trying every
 * line through two of the points finds it exactly. With enough restarts (`n_init=50` on the
 * app's data) sklearn finds the same splits.
 */

/** Spread of a group: sum of squared distances of its points to their centre (km² on a map). */
export function spread(X: Matrix, members: readonly number[]): number {
	if (members.length < 2) return 0;
	const p = X[members[0]].length;
	const mean = new Array<number>(p).fill(0);
	for (const i of members) for (let j = 0; j < p; j++) mean[j] += X[i][j];
	for (let j = 0; j < p; j++) mean[j] /= members.length;
	let s = 0;
	for (const i of members) for (let j = 0; j < p; j++) s += (X[i][j] - mean[j]) ** 2;
	return s;
}

/** Mean of a group's points. */
export function centre(X: Matrix, members: readonly number[]): number[] {
	const p = X[members[0]].length;
	const mean = new Array<number>(p).fill(0);
	for (const i of members) for (let j = 0; j < p; j++) mean[j] += X[i][j] / members.length;
	return mean;
}

export interface Bisection {
	left: number[];
	right: number[];
	/** How much the split lowers the spread: spread(group) − spread(left) − spread(right). */
	drop: number;
}

function bisection(X: Matrix, members: readonly number[], inLeft: (i: number) => boolean) {
	const left = members.filter(inLeft);
	const right = members.filter((i) => !inLeft(i));
	return { left, right, drop: spread(X, members) - spread(X, left) - spread(X, right) };
}

/**
 * Split a group by the straight line through `p` and `q` (2-D): points to the left of the
 * direction p → q go left, the others (including points exactly on the line) go right.
 */
export function splitByLine(
	X: Matrix,
	members: readonly number[],
	p: readonly [number, number],
	q: readonly [number, number]
): Bisection {
	const [dx, dy] = [q[0] - p[0], q[1] - p[1]];
	return bisection(X, members, (i) => dx * (X[i][1] - p[1]) - dy * (X[i][0] - p[0]) > 0);
}

type P2 = readonly [number, number];
const cross = (o: P2, a: P2, b: P2) =>
	(a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);

/** Convex hull of 2-D points (Andrew's monotone chain), counter-clockwise, without collinear points. */
export function convexHull(points: readonly P2[]): P2[] {
	const pts = [...points].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
	if (pts.length < 3) return pts;
	const half = (list: P2[]) => {
		const h: P2[] = [];
		for (const p of list) {
			while (h.length >= 2 && cross(h[h.length - 2], h[h.length - 1], p) <= 0) h.pop();
			h.push(p);
		}
		h.pop();
		return h;
	};
	const hull = [...half(pts), ...half([...pts].reverse())];
	return hull.length ? hull : [pts[0]];
}

/** Whether the segments ab and cd meet (touching counts). */
function segmentsMeet(a: P2, b: P2, c: P2, d: P2): boolean {
	const d1 = cross(c, d, a);
	const d2 = cross(c, d, b);
	const d3 = cross(a, b, c);
	const d4 = cross(a, b, d);
	if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0)))
		return true;
	const on = (p: P2, q: P2, r: P2) =>
		Math.min(p[0], q[0]) <= r[0] &&
		r[0] <= Math.max(p[0], q[0]) &&
		Math.min(p[1], q[1]) <= r[1] &&
		r[1] <= Math.max(p[1], q[1]);
	return (
		(d1 === 0 && on(c, d, a)) ||
		(d2 === 0 && on(c, d, b)) ||
		(d3 === 0 && on(a, b, c)) ||
		(d4 === 0 && on(a, b, d))
	);
}

/**
 * Whether the segment pq reaches into a group of 2-D points: it meets the group's convex hull.
 * Groups made by straight-line splits have hulls that do not overlap, so a short segment
 * reaches into one group only.
 */
export function segmentReaches(X: Matrix, members: readonly number[], p: P2, q: P2): boolean {
	if (members.length < 2) return false;
	const hull = convexHull(members.map((i) => [X[i][0], X[i][1]] as const));
	if (hull.length < 2) return false;
	if (hull.length === 2) return segmentsMeet(p, q, hull[0], hull[1]);
	const inside = (r: P2) => hull.every((a, k) => cross(a, hull[(k + 1) % hull.length], r) >= 0);
	if (inside(p) || inside(q)) return true;
	return hull.some((a, k) => segmentsMeet(p, q, a, hull[(k + 1) % hull.length]));
}

/**
 * The best 2-means split of a group of 2-D points: the split into two non-empty groups with the
 * least total spread. Every split by a straight line arises from a line through two of the
 * points, nudged so that those two (and any others on it) fall to one side or the other: turned
 * a little either way about the midpoint of the pair, or shifted a little either way. The first
 * best split found wins (pairs in index order).
 */
export function bisect(X: Matrix, members: readonly number[]): Bisection {
	const m = members.length;
	if (m < 2) return { left: [...members], right: [], drop: 0 };
	const total = spread(X, members);
	let best: Bisection = { left: [], right: [], drop: -Infinity };
	for (let a = 0; a < m; a++) {
		for (let b = a + 1; b < m; b++) {
			const P = X[members[a]];
			const Q = X[members[b]];
			const [dx, dy] = [Q[0] - P[0], Q[1] - P[1]];
			const [mx, my] = [(P[0] + Q[0]) / 2, (P[1] + Q[1]) / 2];
			const side = members.map((i) => dx * (X[i][1] - P[1]) - dy * (X[i][0] - P[0]));
			const along = members.map((i) => dx * (X[i][0] - mx) + dy * (X[i][1] - my));
			const rules: ((k: number) => boolean)[] = [
				(k) => side[k] > 0 || (side[k] === 0 && along[k] > 0),
				(k) => side[k] > 0 || (side[k] === 0 && along[k] < 0),
				(k) => side[k] >= 0,
				(k) => side[k] > 0
			];
			for (const rule of rules) {
				const left: number[] = [];
				const right: number[] = [];
				members.forEach((i, k) => (rule(k) ? left : right).push(i));
				if (!left.length || !right.length) continue;
				const drop = total - spread(X, left) - spread(X, right);
				if (drop > best.drop + 1e-12) best = { left, right, drop };
			}
		}
	}
	return best;
}

/** One group in a divisive tree. */
export interface GroupNode {
	members: number[];
	spread: number;
	/** Node ids of the two halves, once the group is split. */
	children?: [number, number];
}

/**
 * A divisive tree grown split by split: node 0 is the whole data set, split s (counted from 0)
 * adds nodes 2s + 1 (left half) and 2s + 2 (right half).
 */
export interface DivisiveTree {
	nodes: GroupNode[];
	/** Node id split at each step. */
	splits: number[];
}

export function rootTree(X: Matrix): DivisiveTree {
	const all = X.map((_, i) => i);
	return { nodes: [{ members: all, spread: spread(X, all) }], splits: [] };
}

/** A new tree with node `id` split into the two halves given. */
export function withSplit(X: Matrix, tree: DivisiveTree, id: number, cut: Bisection): DivisiveTree {
	const next = tree.nodes.length;
	const nodes = tree.nodes.map((nd, i) =>
		i === id ? { ...nd, children: [next, next + 1] as [number, number] } : nd
	);
	nodes.push(
		{ members: cut.left, spread: spread(X, cut.left) },
		{ members: cut.right, spread: spread(X, cut.right) }
	);
	return { nodes, splits: [...tree.splits, id] };
}

/** The tree before the last split. */
export function withoutLastSplit(tree: DivisiveTree): DivisiveTree {
	const id = tree.splits.at(-1);
	if (id === undefined) return tree;
	const nodes = tree.nodes
		.slice(0, -2)
		.map((nd, i) => (i === id ? { members: nd.members, spread: nd.spread } : nd));
	return { nodes, splits: tree.splits.slice(0, -1) };
}

/** Node ids of the groups not split yet, in tree order (left half before right half). */
export function leafGroups(tree: DivisiveTree): number[] {
	const out: number[] = [];
	const walk = (id: number) => {
		const c = tree.nodes[id].children;
		if (c) c.forEach(walk);
		else out.push(id);
	};
	walk(0);
	return out;
}

/** Total spread of the groups not split yet: sklearn's `inertia_`. */
export function totalSpread(tree: DivisiveTree): number {
	return leafGroups(tree).reduce((s, id) => s + tree.nodes[id].spread, 0);
}

/** Group label per point, numbered 0, 1, … by first appearance. */
export function treeLabels(tree: DivisiveTree, n: number): number[] {
	const leafOf = new Array<number>(n);
	for (const id of leafGroups(tree)) for (const i of tree.nodes[id].members) leafOf[i] = id;
	const ids = new Map<number, number>();
	return leafOf.map((id) => {
		if (!ids.has(id)) ids.set(id, ids.size);
		return ids.get(id)!;
	});
}

/**
 * Bisecting k-means: `nSplits` times, split the group with the largest spread (the first one in
 * node order on ties) by its best 2-means split. The tree after the first s splits is the
 * clustering into s + 1 groups.
 */
export function bisectingKMeans(X: Matrix, nSplits: number): DivisiveTree {
	let tree = rootTree(X);
	for (let s = 0; s < nSplits; s++) {
		let id = -1;
		for (const leaf of leafGroups(tree).sort((a, b) => a - b))
			if (
				tree.nodes[leaf].members.length > 1 &&
				(id < 0 || tree.nodes[leaf].spread > tree.nodes[id].spread)
			)
				id = leaf;
		if (id < 0) break;
		tree = withSplit(X, tree, id, bisect(X, tree.nodes[id].members));
	}
	return tree;
}

/** The first `s` splits of a tree. */
export function firstSplits(tree: DivisiveTree, s: number): DivisiveTree {
	let t = tree;
	while (t.splits.length > s) t = withoutLastSplit(t);
	return t;
}
