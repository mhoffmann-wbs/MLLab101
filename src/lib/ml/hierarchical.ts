import { sqDistance } from './kmeans.ts';
import type { Matrix } from './linalg.ts';

/**
 * Agglomerative clustering (scipy `linkage`, Euclidean): start with every point as its own
 * cluster and repeatedly merge the two closest clusters. "Closest" depends on the linkage.
 */
export type Linkage = 'single' | 'complete' | 'average' | 'ward';

/** One row of scipy's linkage matrix: cluster ids a < b, merge distance, size of the new cluster. */
export interface Merge {
	a: number;
	b: number;
	distance: number;
	size: number;
}

/**
 * Distance between two clusters (lists of row indices):
 * - single: closest pair; complete: farthest pair; average: mean over all pairs;
 * - ward: √(2·|A|·|B| / (|A| + |B|)) · ‖mean(A) − mean(B)‖, so that ½·distance² is the increase
 *   in within-cluster sum of squares caused by the merge.
 */
export function clusterDistance(X: Matrix, A: number[], B: number[], method: Linkage): number {
	if (method === 'ward') {
		const p = X[0].length;
		const ca = new Array<number>(p).fill(0);
		const cb = new Array<number>(p).fill(0);
		for (const i of A) for (let j = 0; j < p; j++) ca[j] += X[i][j] / A.length;
		for (const i of B) for (let j = 0; j < p; j++) cb[j] += X[i][j] / B.length;
		const w = (2 * A.length * B.length) / (A.length + B.length);
		return Math.sqrt(w * sqDistance(ca, cb));
	}
	let min = Infinity;
	let max = -Infinity;
	let sum = 0;
	for (const i of A)
		for (const j of B) {
			const d = Math.sqrt(sqDistance(X[i], X[j]));
			min = Math.min(min, d);
			max = Math.max(max, d);
			sum += d;
		}
	return method === 'single' ? min : method === 'complete' ? max : sum / (A.length * B.length);
}

/**
 * The n − 1 merges, in order. Leaves are ids 0…n−1, the cluster made by merge i gets id n + i.
 * Ties go to the pair with the smallest ids.
 *
 * The distances of a merged cluster to all others come from the Lance–Williams update instead
 * of `clusterDistance` on the member lists (same values, O(n²) per merge), so a few hundred
 * points stay fast.
 */
export function linkage(X: Matrix, method: Linkage): Merge[] {
	const n = X.length;
	// D[s][t]: distance between the clusters in slots s and t; a merged cluster reuses a slot
	const D = X.map((x) => Float64Array.from(X, (z) => Math.sqrt(sqDistance(x, z))));
	const size = new Array<number>(n).fill(1);
	// Active clusters in increasing id order: [slot, id]; new ids are the largest, so they go last
	let active: [number, number][] = X.map((_, i) => [i, i]);
	const merges: Merge[] = [];
	for (let step = 0; step < n - 1; step++) {
		let bu = 0;
		let bv = 1;
		let best = Infinity;
		for (let u = 0; u < active.length; u++) {
			const row = D[active[u][0]];
			for (let v = u + 1; v < active.length; v++) {
				const d = row[active[v][0]];
				if (d < best) {
					best = d;
					bu = u;
					bv = v;
				}
			}
		}
		const [si, a] = active[bu];
		const [sj, b] = active[bv];
		const ni = size[si];
		const nj = size[sj];
		for (const [sk] of active) {
			if (sk === si || sk === sj) continue;
			const dik = D[si][sk];
			const djk = D[sj][sk];
			const nk = size[sk];
			let d: number;
			if (method === 'single') d = Math.min(dik, djk);
			else if (method === 'complete') d = Math.max(dik, djk);
			else if (method === 'average') d = (ni * dik + nj * djk) / (ni + nj);
			else
				d = Math.sqrt(
					Math.max(
						0,
						((ni + nk) * dik * dik + (nj + nk) * djk * djk - nk * best * best) / (ni + nj + nk)
					)
				);
			D[si][sk] = d;
			D[sk][si] = d;
		}
		size[si] = ni + nj;
		active = active.filter(([s]) => s !== si && s !== sj);
		active.push([si, n + step]);
		merges.push({ a, b, distance: best, size: ni + nj });
	}
	return merges;
}

/** Cluster label per point after the first `nMerges` merges, numbered 0, 1, … by first appearance. */
export function labelsAfter(merges: Merge[], n: number, nMerges: number): number[] {
	const parent = Array.from({ length: n + merges.length }, (_, i) => i);
	const root = (i: number): number => (parent[i] === i ? i : (parent[i] = root(parent[i])));
	merges.slice(0, nMerges).forEach((m, step) => {
		parent[root(m.a)] = n + step;
		parent[root(m.b)] = n + step;
	});
	const ids = new Map<number, number>();
	return Array.from({ length: n }, (_, i) => {
		const r = root(i);
		if (!ids.has(r)) ids.set(r, ids.size);
		return ids.get(r)!;
	});
}

/** Labels for k clusters: undo the last k − 1 merges (scipy `fcluster(Z, k, 'maxclust')`). */
export function cutTree(merges: Merge[], n: number, k: number): number[] {
	return labelsAfter(merges, n, Math.max(0, n - Math.max(1, Math.min(k, n))));
}

/** Labels when the dendrogram is cut at `height`: keep the merges at or below it. */
export function cutAtHeight(merges: Merge[], n: number, height: number): number[] {
	return labelsAfter(merges, n, merges.filter((m) => m.distance <= height).length);
}

export interface DendrogramNode {
	id: number;
	/** Horizontal position in leaf units: leaves at 0…n−1, a merge at the mean of its children. */
	x: number;
	/** Merge distance; 0 for leaves. */
	height: number;
	children?: [number, number];
}

/**
 * Layout for drawing a dendrogram: the leaf order (scipy `dendrogram(Z)['leaves']`, first id on
 * the left) and the position of every node, indexed by cluster id. `merges` may also be the
 * first few merges only (a forest): its trees are then placed side by side, ordered by their
 * smallest point index.
 */
export function dendrogramLayout(merges: Merge[], n: number) {
	const leaves: number[] = [];
	const nodes: DendrogramNode[] = new Array(n + merges.length);
	const place = (id: number): DendrogramNode => {
		if (id < n) {
			nodes[id] = { id, x: leaves.length, height: 0 };
			leaves.push(id);
			return nodes[id];
		}
		const m = merges[id - n];
		const left = place(m.a);
		const right = place(m.b);
		nodes[id] = { id, x: (left.x + right.x) / 2, height: m.distance, children: [m.a, m.b] };
		return nodes[id];
	};
	const used = new Set(merges.flatMap((m) => [m.a, m.b]));
	const firstLeaf = (id: number): number =>
		id < n ? id : Math.min(firstLeaf(merges[id - n].a), firstLeaf(merges[id - n].b));
	const roots = Array.from({ length: n + merges.length }, (_, id) => id).filter(
		(id) => !used.has(id)
	);
	roots.sort((u, v) => firstLeaf(u) - firstLeaf(v)).forEach(place);
	return { leaves, nodes };
}
