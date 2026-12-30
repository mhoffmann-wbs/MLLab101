import { kDistances } from './dbscan.ts';
import type { Matrix } from './linalg.ts';

/**
 * HDBSCAN (sklearn `HDBSCAN`, Euclidean, excess-of-mass selection, no single cluster), built in
 * the same steps as sklearn:
 *
 * 1. core distance of each point = distance to its `minSamples`-th nearest point, itself counted;
 * 2. mutual reachability d(a, b) = max(core a, core b, ‖a − b‖);
 * 3. minimum spanning tree of that graph (Prim, as in sklearn's `mst_from_data_matrix`);
 * 4. single linkage from the sorted tree edges: the clusters for every ε at once;
 * 5. condensed tree: walking from the top, a split only counts if both sides have at least
 *    `minClusterSize` points; a smaller side "falls out" of its cluster at that level;
 * 6. stability of a cluster = Σ over its points of (λ when the point leaves − λ at the birth),
 *    with λ = 1/ε;
 * 7. excess of mass: bottom-up, a cluster is kept if it is at least as stable as its children
 *    together, otherwise the children (or their kept descendants) replace it. The root is never
 *    kept.
 *
 * Labels number the kept clusters in the order of their condensed ids, as in sklearn.
 */

export interface MstEdge {
	a: number;
	b: number;
	/** Mutual reachability distance (= the ε at which a and b become connected). */
	d: number;
}

/** One condensed cluster. Ids run from 0 (the root) in the order sklearn creates them. */
export interface CondensedCluster {
	id: number;
	/** Parent cluster id, −1 for the root. */
	parent: number;
	children: number[];
	/** λ at which the cluster splits off its parent (0 for the root). */
	birth: number;
	/** Largest λ at which a point or child leaves it. */
	death: number;
	/** Points at birth. */
	size: number;
	/** Points that leave this cluster directly (not via a child), with the λ at which they leave. */
	drops: { point: number; lambda: number }[];
	stability: number;
	/** Kept by the excess-of-mass selection. */
	selected: boolean;
}

export interface HdbscanResult {
	labels: number[];
	coreDistances: number[];
	/** Minimum spanning tree edges, sorted by distance (ties in numpy's order). */
	mst: MstEdge[];
	clusters: CondensedCluster[];
	/** Per point: the condensed cluster it leaves and at which λ. */
	leaves: { cluster: number; lambda: number }[];
	/** Kept cluster ids in label order. */
	selected: number[];
}

/** Prim's algorithm on mutual reachability, step for step as sklearn's `mst_from_data_matrix`. */
export function mutualReachabilityMst(X: Matrix, core: number[]): MstEdge[] {
	const n = X.length;
	const inTree = new Uint8Array(n);
	const minReach = new Float64Array(n).fill(Infinity);
	const source = new Int32Array(n).fill(1);
	const edges: MstEdge[] = [];
	let current = 0;
	for (let i = 0; i < n - 1; i++) {
		inTree[current] = 1;
		let best = Number.MAX_VALUE;
		let from = 0;
		let to = 0;
		for (let j = 0; j < n; j++) {
			if (inTree[j]) continue;
			const dx = X[current][0] - X[j][0];
			const dy = X[current][1] - X[j][1];
			const mr = Math.max(core[current], core[j], Math.sqrt(dx * dx + dy * dy));
			if (mr < minReach[j]) {
				minReach[j] = mr;
				source[j] = current;
				if (mr < best) {
					best = mr;
					from = current;
					to = j;
				}
			} else if (minReach[j] < best) {
				best = minReach[j];
				from = source[j];
				to = j;
			}
		}
		edges.push({ a: from, b: to, d: best });
		current = to;
	}
	return numpyArgsort(edges.map((e) => e.d)).map((i) => edges[i]);
}

/**
 * numpy's default `argsort` (introsort: median-of-3 quicksort, insertion sort below 16 elements,
 * heapsort when too deep), ported step for step. It is not stable, and sklearn sorts the spanning
 * tree with it, so equal edge lengths keep the same order here as in sklearn (numpy's generic
 * code, used everywhere but on x86 with AVX-512).
 */
export function numpyArgsort(v: ArrayLike<number>): number[] {
	const t = Array.from({ length: v.length }, (_, i) => i);
	const swap = (i: number, j: number) => ([t[i], t[j]] = [t[j], t[i]]);
	const heapsort = (lo: number, n: number) => {
		const A = (k: number) => t[lo + k - 1];
		const S = (k: number, x: number) => (t[lo + k - 1] = x);
		const sift = (tmp: number, i: number, n: number) => {
			for (let j = i << 1; j <= n;) {
				if (j < n && v[A(j)] < v[A(j + 1)]) j++;
				if (v[tmp] < v[A(j)]) {
					S(i, A(j));
					i = j;
					j += j;
				} else break;
			}
			S(i, tmp);
		};
		for (let l = n >> 1; l > 0; l--) sift(A(l), l, n);
		while (n > 1) {
			const tmp = A(n);
			S(n, A(1));
			n--;
			sift(tmp, 1, n);
		}
	};
	let pl = 0;
	let pr = v.length - 1;
	const stack: number[] = [];
	const depth: number[] = [];
	let cdepth = 2 * (31 - Math.clz32(Math.max(1, v.length))); // npy_get_msb
	for (;;) {
		if (cdepth < 0) heapsort(pl, pr - pl + 1);
		else {
			while (pr - pl > 15) {
				const pm = pl + ((pr - pl) >> 1);
				if (v[t[pm]] < v[t[pl]]) swap(pm, pl);
				if (v[t[pr]] < v[t[pm]]) swap(pr, pm);
				if (v[t[pm]] < v[t[pl]]) swap(pm, pl);
				const vp = v[t[pm]];
				let pi = pl;
				let pj = pr - 1;
				swap(pm, pj);
				for (;;) {
					do pi++;
					while (v[t[pi]] < vp);
					do pj--;
					while (vp < v[t[pj]]);
					if (pi >= pj) break;
					swap(pi, pj);
				}
				swap(pi, pr - 1);
				if (pi - pl < pr - pi) {
					stack.push(pi + 1, pr);
					pr = pi - 1;
				} else {
					stack.push(pl, pi - 1);
					pl = pi + 1;
				}
				depth.push(--cdepth);
			}
			for (let pi = pl + 1; pi <= pr; pi++) {
				const vi = t[pi];
				const vp = v[vi];
				let pj = pi;
				while (pj > pl && vp < v[t[pj - 1]]) {
					t[pj] = t[pj - 1];
					pj--;
				}
				t[pj] = vi;
			}
		}
		if (!stack.length) break;
		pr = stack.pop()!;
		pl = stack.pop()!;
		cdepth = depth.pop()!;
	}
	return t;
}

/** Single linkage rows (scipy format: left, right, distance, size) from the sorted MST. */
function singleLinkage(n: number, mst: MstEdge[]) {
	const parent = new Int32Array(2 * n - 1).fill(-1);
	const size = new Int32Array(2 * n - 1);
	size.fill(1, 0, n);
	const find = (x: number) => {
		let r = x;
		while (parent[r] !== -1) r = parent[r];
		while (x !== r && parent[x] !== r) {
			const next = parent[x];
			parent[x] = r;
			x = next;
		}
		return r;
	};
	return mst.map((e, i) => {
		const left = find(e.a);
		const right = find(e.b);
		const node = n + i;
		parent[left] = node;
		parent[right] = node;
		size[node] = size[left] + size[right];
		return { left, right, d: e.d, size: size[node] };
	});
}

export function hdbscan(
	X: Matrix,
	minClusterSize: number,
	minSamples = minClusterSize
): HdbscanResult {
	const n = X.length;
	const coreDistances = kDistances(X, Math.min(minSamples, n));
	const mst = mutualReachabilityMst(X, coreDistances);
	const tree = singleLinkage(n, mst);
	const sizeOf = (node: number) => (node < n ? 1 : tree[node - n].size);

	/** Breadth-first walk of the single-linkage tree below a node, as sklearn's `bfs_from_hierarchy`. */
	const bfs = (root: number) => {
		const out: number[] = [];
		let queue = [root];
		while (queue.length) {
			out.push(...queue);
			const next: number[] = [];
			for (const x of queue) if (x >= n) next.push(tree[x - n].left, tree[x - n].right);
			queue = next;
		}
		return out;
	};

	// Condense (sklearn `_condense_tree`); condensed ids are 0-based here (sklearn: id + n)
	const clusters: CondensedCluster[] = [];
	const leaves: HdbscanResult['leaves'] = X.map(() => ({ cluster: 0, lambda: 0 }));
	const newCluster = (parent: number, birth: number, size: number) => {
		const c: CondensedCluster = {
			id: clusters.length,
			parent,
			children: [],
			birth,
			death: birth,
			size,
			drops: [],
			stability: 0,
			selected: false
		};
		clusters.push(c);
		if (parent >= 0) clusters[parent].children.push(c.id);
		return c.id;
	};
	const root = 2 * n - 2;
	const relabel = new Map<number, number>([[root, newCluster(-1, 0, n)]]);
	const ignore = new Set<number>();
	const fallOut = (cluster: number, node: number, lambda: number) => {
		for (const sub of bfs(node)) {
			if (sub < n) {
				clusters[cluster].drops.push({ point: sub, lambda });
				leaves[sub] = { cluster, lambda };
			}
			ignore.add(sub);
		}
	};
	if (n > 1)
		for (const node of bfs(root)) {
			if (node < n || ignore.has(node)) continue;
			const { left, right, d } = tree[node - n];
			const lambda = d > 0 ? 1 / d : Infinity;
			const c = relabel.get(node)!;
			const lc = sizeOf(left);
			const rc = sizeOf(right);
			if (lc >= minClusterSize && rc >= minClusterSize) {
				relabel.set(left, newCluster(c, lambda, lc));
				relabel.set(right, newCluster(c, lambda, rc));
			} else if (lc < minClusterSize && rc < minClusterSize) {
				fallOut(c, left, lambda);
				fallOut(c, right, lambda);
			} else if (lc < minClusterSize) {
				relabel.set(right, c);
				fallOut(c, left, lambda);
			} else {
				relabel.set(left, c);
				fallOut(c, right, lambda);
			}
		}

	// Stability (sklearn `_compute_stability`) and death
	for (const c of clusters) {
		let s = 0;
		let death = c.birth;
		for (const p of c.drops) {
			s += p.lambda - c.birth;
			death = Math.max(death, p.lambda);
		}
		for (const ch of c.children) {
			s += (clusters[ch].birth - c.birth) * clusters[ch].size;
			death = Math.max(death, clusters[ch].birth);
		}
		c.stability = s;
		c.death = death;
	}

	// Excess of mass (sklearn `_get_clusters`, eom, allow_single_cluster=False)
	const subtree = clusters.map((c) => c.stability);
	const keep = clusters.map((c) => c.id !== 0);
	const below = (id: number): number[] => clusters[id].children.flatMap((ch) => [ch, ...below(ch)]);
	for (let id = clusters.length - 1; id >= 1; id--) {
		const kids = clusters[id].children.reduce((s, ch) => s + subtree[ch], 0);
		if (kids > subtree[id]) {
			keep[id] = false;
			subtree[id] = kids;
		} else for (const sub of below(id)) keep[sub] = false;
	}
	const selected = clusters.filter((c) => keep[c.id]).map((c) => c.id);
	for (const id of selected) clusters[id].selected = true;

	// Labelling (sklearn `_do_labelling`): a point belongs to the kept cluster above the one it leaves
	const labelOf = new Map(selected.map((id, i) => [id, i]));
	const labels = leaves.map(({ cluster }) => {
		for (let c = cluster; c > 0; c = clusters[c].parent) if (labelOf.has(c)) return labelOf.get(c)!;
		return -1;
	});
	return { labels, coreDistances, mst, clusters, leaves, selected };
}

/**
 * One level of the hierarchy: the condensed cluster each point is in at `lambda` (= 1/ε), or −1
 * once it has fallen out. At a split level the points are still in the parent.
 */
export function levelAt(result: HdbscanResult, lambda: number): number[] {
	const { clusters, leaves } = result;
	return leaves.map(({ cluster, lambda: out }) => {
		if (lambda > out) return -1;
		// deepest ancestor (from the cluster it leaves upwards) that already exists at this level
		let c = cluster;
		while (c > 0 && clusters[c].birth >= lambda) c = clusters[c].parent;
		return c;
	});
}
