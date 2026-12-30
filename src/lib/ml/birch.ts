import { cutTree, linkage } from './hierarchical.ts';
import type { Matrix } from './linalg.ts';

/**
 * BIRCH (sklearn `Birch`): one pass over the data that keeps only clustering features
 * CF = (N, LS, SS) — the count, the linear sum and the sum of squared norms of the points in a
 * subcluster — in a height-balanced tree. A new point walks down to the closest leaf entry and is
 * absorbed if the merged radius stays within the threshold, otherwise it opens a new entry. A
 * node with more than `branchingFactor` entries is split around its two farthest entries.
 *
 * The arithmetic follows sklearn's `_birch.py` step by step (same products, same order), so the
 * tree, the leaf order and the subcluster centres match it exactly.
 */

/** A clustering feature: what BIRCH keeps of a group of points. */
export interface CF {
	n: number;
	ls: number[];
	ss: number;
}

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
	let s = 0;
	for (let j = 0; j < a.length; j++) s += a[j] * b[j];
	return s;
};

/** CF of a single point. */
export const pointCF = (x: ArrayLike<number>): CF => ({ n: 1, ls: Array.from(x), ss: dot(x, x) });

export const centreOf = (cf: CF): number[] => cf.ls.map((v) => v / cf.n);

/** Squared radius as sklearn computes it when it tries a merge: centre = (1/N)·LS. */
function mergedSqRadius(a: CF, b: CF): { n: number; ls: number[]; ss: number; sq: number } {
	const ss = a.ss + b.ss;
	const ls = a.ls.map((v, j) => v + b.ls[j]);
	const n = a.n + b.n;
	const inv = 1 / n;
	const c = ls.map((v) => inv * v);
	return { n, ls, ss, sq: ss / n - dot(c, c) };
}

/** Root-mean-square distance of the points to their centre: √(SS/N − ‖LS/N‖²). */
export function radiusOf(cf: CF): number {
	const c = centreOf(cf);
	return Math.sqrt(Math.max(0, cf.ss / cf.n - dot(c, c)));
}

/** Radius of the union of two CFs (what a merge would give). */
export function mergedRadius(a: CF, b: CF): number {
	return Math.sqrt(Math.max(0, mergedSqRadius(a, b).sq));
}

/** Whether `b` may be merged into `a` under the threshold (sklearn: radius² ≤ threshold²). */
export function fitsWithin(a: CF, b: CF, threshold: number): boolean {
	return mergedSqRadius(a, b).sq <= threshold ** 2;
}

export const addCF = (a: CF, b: CF): CF => ({
	n: a.n + b.n,
	ls: a.ls.map((v, j) => v + b.ls[j]),
	ss: a.ss + b.ss
});

class Sub implements CF {
	n = 0;
	ls: number[] = [];
	ss = 0;
	centroid: number[] = [];
	sqNorm = 0;
	child: CFNode | null = null;
	readonly id: number;
	constructor(id: number, x?: ArrayLike<number>) {
		this.id = id;
		if (x) {
			this.n = 1;
			this.ls = Array.from(x);
			this.centroid = this.ls;
			this.ss = this.sqNorm = dot(x, x);
		}
	}
	update(o: Sub) {
		this.n += o.n;
		this.ls = this.ls.length ? this.ls.map((v, j) => v + o.ls[j]) : o.ls.slice();
		this.ss += o.ss;
		this.centroid = this.ls.map((v) => v / this.n);
		this.sqNorm = dot(this.centroid, this.centroid);
	}
	merge(o: Sub, threshold: number): boolean {
		const m = mergedSqRadius(this, o);
		if (m.sq <= threshold ** 2) {
			const inv = 1 / m.n;
			this.n = m.n;
			this.ls = m.ls;
			this.ss = m.ss;
			this.centroid = m.ls.map((v) => inv * v);
			this.sqNorm = dot(this.centroid, this.centroid);
			return true;
		}
		return false;
	}
}

class CFNode {
	subs: Sub[] = [];
	prev: CFNode | null = null;
	next: CFNode | null = null;
	readonly id: number;
	readonly leaf: boolean;
	constructor(id: number, leaf: boolean) {
		this.id = id;
		this.leaf = leaf;
	}
}

/** What happened to one point on its way into the tree. */
export interface InsertEvent {
	/** Id of the leaf entry that holds the point afterwards. */
	entry: number;
	/** Absorbed into the closest leaf entry, or opened a new one. */
	action: 'absorb' | 'new';
	/** The closest leaf entry the point was compared with (−1 for the very first point). */
	nearest: number;
	/** Radius that entry would have had with the point. */
	radiusIfMerged: number;
	/** Node ids from the root down to the leaf the point went into (before any split). */
	path: number[];
	/** Ids of the nodes that overflowed and were split, from the leaf up. */
	split: number[];
	/** The root was split, so the tree grew one level. */
	grew: boolean;
}

export interface SnapEntry {
	id: number;
	n: number;
	centre: number[];
	radius: number;
	child?: SnapNode;
}
export interface SnapNode {
	id: number;
	leaf: boolean;
	entries: SnapEntry[];
}

export interface BirchOptions {
	threshold: number;
	branchingFactor: number;
}

/** The CF tree, filled one point at a time (`Birch.partial_fit` with single rows). */
export class CFTree {
	root: CFNode;
	private first: CFNode;
	private nextSub = 0;
	private nextNode = 0;
	readonly options: BirchOptions;
	constructor(options: BirchOptions) {
		this.options = options;
		this.root = this.node(true);
		this.first = this.root;
	}
	private node(leaf: boolean) {
		return new CFNode(this.nextNode++, leaf);
	}

	insert(x: ArrayLike<number>): InsertEvent {
		const sub = new Sub(this.nextSub++, x);
		const ev: InsertEvent = {
			entry: sub.id,
			action: 'new',
			nearest: -1,
			radiusIfMerged: NaN,
			path: [],
			split: [],
			grew: false
		};
		if (this.insertInto(this.root, sub, ev)) {
			ev.split.push(this.root.id);
			const [s1, s2] = this.splitNode(this.root);
			const root = this.node(false);
			root.subs.push(s1, s2);
			this.root = root;
			ev.grew = true;
		}
		return ev;
	}

	/** sklearn `_CFNode.insert_cf_subcluster`: true if `node` now overflows. */
	private insertInto(node: CFNode, sub: Sub, ev: InsertEvent): boolean {
		ev.path.push(node.id);
		if (!node.subs.length) {
			node.subs.push(sub);
			return false;
		}
		const { threshold, branchingFactor } = this.options;
		let best = 0;
		let bestD = Infinity;
		node.subs.forEach((s, i) => {
			const d = dot(s.centroid, sub.centroid) * -2 + s.sqNorm;
			if (d < bestD) {
				bestD = d;
				best = i;
			}
		});
		const closest = node.subs[best];
		if (closest.child) {
			if (!this.insertInto(closest.child, sub, ev)) {
				closest.update(sub);
				return false;
			}
			ev.split.push(closest.child.id);
			const [s1, s2] = this.splitNode(closest.child);
			node.subs[best] = s1;
			node.subs.push(s2);
			return node.subs.length > branchingFactor;
		}
		ev.nearest = closest.id;
		ev.radiusIfMerged = mergedRadius(closest, sub);
		if (closest.merge(sub, threshold)) {
			ev.action = 'absorb';
			ev.entry = closest.id;
			return false;
		}
		node.subs.push(sub);
		return node.subs.length > branchingFactor;
	}

	/** sklearn `_split_node`: the two farthest entries seed two new nodes, the rest go to the closer seed. */
	private splitNode(node: CFNode): [Sub, Sub] {
		const s1 = new Sub(this.nextSub++);
		const s2 = new Sub(this.nextSub++);
		// the first new node keeps the old node's id (and so its colour in the app)
		const n1 = new CFNode(node.id, node.leaf);
		const n2 = this.node(node.leaf);
		s1.child = n1;
		s2.child = n2;
		if (node.leaf) {
			if (node.prev) node.prev.next = n1;
			else this.first = n1;
			n1.prev = node.prev;
			n1.next = n2;
			n2.prev = n1;
			n2.next = node.next;
			if (node.next) node.next.prev = n2;
		}
		const C = node.subs.map((s) => s.centroid);
		const XX = C.map((c) => dot(c, c));
		const m = C.length;
		// euclidean_distances(C, squared=True): (−2·cᵢ·cⱼ + ‖cᵢ‖²) + ‖cⱼ‖², clipped at 0, diagonal 0
		const D = C.map((ci, i) =>
			C.map((cj, j) => (i === j ? 0 : Math.max(0, -2 * dot(ci, cj) + XX[i] + XX[j])))
		);
		let f0 = 0;
		let f1 = 0;
		let max = -Infinity;
		for (let i = 0; i < m; i++)
			for (let j = 0; j < m; j++)
				if (D[i][j] > max) {
					max = D[i][j];
					f0 = i;
					f1 = j;
				}
		node.subs.forEach((s, i) => {
			if (i === f0 || D[f0][i] < D[f1][i]) {
				n1.subs.push(s);
				s1.update(s);
			} else {
				n2.subs.push(s);
				s2.update(s);
			}
		});
		return [s1, s2];
	}

	/** Leaves from left to right (sklearn's linked list of leaves). */
	leaves(): CFNode[] {
		const out: CFNode[] = [];
		for (let l: CFNode | null = this.first; l; l = l.next) out.push(l);
		return out;
	}

	/** The leaf entries in sklearn's order (`subcluster_centers_`), with the leaf each sits in. */
	summaries(): {
		id: number;
		leaf: number;
		n: number;
		ls: number[];
		ss: number;
		centre: number[];
		radius: number;
	}[] {
		return this.leaves().flatMap((l) =>
			l.subs.map((s) => ({
				id: s.id,
				leaf: l.id,
				n: s.n,
				ls: s.ls.slice(),
				ss: s.ss,
				centre: s.centroid.slice(),
				radius: radiusOf(s)
			}))
		);
	}

	snapshot(): SnapNode {
		const snap = (node: CFNode): SnapNode => ({
			id: node.id,
			leaf: node.leaf,
			entries: node.subs.map((s) => ({
				id: s.id,
				n: s.n,
				centre: s.centroid.slice(),
				radius: radiusOf(s),
				...(s.child ? { child: snap(s.child) } : {})
			}))
		});
		return snap(this.root);
	}

	/** Levels of the tree (1 = a single leaf). */
	height(): number {
		let h = 1;
		for (let n = this.root; !n.leaf; n = n.subs[0].child!) h++;
		return h;
	}
}

/** Builds the CF tree from all rows, in order (`Birch(...).fit(X)` up to the global step). */
export function buildTree(X: Matrix, options: BirchOptions): CFTree {
	const tree = new CFTree(options);
	for (const x of X) tree.insert(x);
	return tree;
}

export interface BirchStep {
	/** Points inserted so far. */
	count: number;
	event: InsertEvent | null;
	tree: SnapNode;
	summaries: ReturnType<CFTree['summaries']>;
	height: number;
}

/** Every state of the tree while the rows stream in: before the first point, then after each one. */
export function birchPath(X: Matrix, options: BirchOptions): BirchStep[] {
	const tree = new CFTree(options);
	const steps: BirchStep[] = [
		{ count: 0, event: null, tree: tree.snapshot(), summaries: [], height: 1 }
	];
	X.forEach((x, i) => {
		const event = tree.insert(x);
		steps.push({
			count: i + 1,
			event,
			tree: tree.snapshot(),
			summaries: tree.summaries(),
			height: tree.height()
		});
	});
	return steps;
}

/**
 * Index of the closest centre for every row, as sklearn's `pairwise_distances_argmin` with the
 * centres' squared norms: (−2·x·c + ‖x‖²) + ‖c‖², first index on ties.
 */
export function nearestCentre(X: Matrix, centres: Matrix): number[] {
	const cc = centres.map((c) => dot(c, c));
	return X.map((x) => {
		const xx = dot(x, x);
		let best = 0;
		let bestD = Infinity;
		centres.forEach((c, j) => {
			const d = Math.max(0, -2 * dot(x, c) + xx + cc[j]);
			if (d < bestD) {
				bestD = d;
				best = j;
			}
		});
		return best;
	});
}

/**
 * The global step: Ward linkage on the subcluster centres (sklearn's default for an integer
 * `n_clusters`), cut into k groups; every row then takes the group of its closest centre. With
 * fewer centres than k every centre is its own group, as in sklearn. Labels are numbered by first
 * appearance among the centres.
 */
export function globalStep(
	X: Matrix,
	centres: Matrix,
	k: number
): { centreLabels: number[]; labels: number[] } {
	const centreLabels =
		centres.length < k || centres.length < 2
			? centres.map((_, i) => i)
			: cutTree(linkage(centres, 'ward'), centres.length, k);
	const nearest = nearestCentre(X, centres);
	return { centreLabels, labels: nearest.map((j) => centreLabels[j]) };
}

/** BIRCH from start to end: the tree, its leaf entries and the labels after the global step. */
export function birch(X: Matrix, options: BirchOptions & { k: number }) {
	const tree = buildTree(X, options);
	const summaries = tree.summaries();
	const centres = summaries.map((s) => s.centre);
	return { tree, summaries, centres, ...globalStep(X, centres, options.k) };
}

/** Within-summary sum of squares: Σ (SS − ‖LS‖²/N), the spread the summaries hide. */
export function summarySpread(cfs: CF[]): number {
	return cfs.reduce((s, cf) => s + Math.max(0, cf.ss - dot(cf.ls, cf.ls) / cf.n), 0);
}
