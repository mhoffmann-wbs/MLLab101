import { kDistances } from './dbscan.ts';
import { sqDistance } from './kmeans.ts';
import type { Matrix } from './linalg.ts';

/**
 * OPTICS (sklearn `OPTICS`, Euclidean, max_eps = ∞). It walks through the points so that each
 * next point is the unvisited one that is easiest to reach from those visited so far, and records
 * that reachability distance. The resulting reachability plot holds the DBSCAN clusterings for
 * every ε at once: dense groups are valleys, gaps are peaks.
 *
 * - core distance = distance to the `minSamples`-th nearest point, itself counted;
 * - reachability of q from p = max(core p, ‖p − q‖), kept at its smallest over the visited p;
 * - distances are computed and rounded (15 decimals) as sklearn does, so ties resolve alike.
 */

export interface OpticsResult {
	/** Point indices in the order OPTICS visits them. */
	ordering: number[];
	/** Reachability distance per point (∞ for the first point of each connected walk). */
	reachability: number[];
	coreDistances: number[];
	/** The visited point that set each point's reachability (−1 if none). */
	predecessor: number[];
}

/** numpy's `np.around(x, 15)`: scale, round half to even, scale back. */
function around15(x: number): number {
	if (!Number.isFinite(x)) return x;
	const y = x * 1e15;
	let r = Math.round(y);
	if (r - y === 0.5 && r % 2 !== 0) r -= 1; // half to even
	return r / 1e15;
}

export function optics(X: Matrix, minSamples: number): OpticsResult {
	const n = X.length;
	const coreDistances = kDistances(X, Math.min(minSamples, n)).map(around15);
	const reachability = X.map(() => Infinity);
	const predecessor = X.map(() => -1);
	const processed = new Uint8Array(n);
	const ordering: number[] = [];
	for (let step = 0; step < n; step++) {
		// first unprocessed point with the smallest reachability (np.argmin)
		let point = -1;
		for (let i = 0; i < n; i++)
			if (!processed[i] && (point < 0 || reachability[i] < reachability[point])) point = i;
		processed[point] = 1;
		ordering.push(point);
		if (!Number.isFinite(coreDistances[point])) continue;
		for (let q = 0; q < n; q++) {
			if (processed[q]) continue;
			// OPTICS' default metric is minkowski (p = 2): the direct √Σ(x − y)², not the dot-product form
			const d = Math.sqrt(sqDistance(X[point], X[q]));
			const r = around15(Math.max(d, coreDistances[point]));
			if (r < reachability[q]) {
				reachability[q] = r;
				predecessor[q] = point;
			}
		}
	}
	return { ordering, reachability, coreDistances, predecessor };
}

/**
 * Clusters from a cut of the reachability plot at `eps` (sklearn `cluster_optics_dbscan`): a new
 * cluster starts wherever the plot rises above eps at a point that is core for eps. Equals DBSCAN
 * with that eps up to border points.
 */
export function opticsCut(r: OpticsResult, eps: number): number[] {
	const labels = r.reachability.map(() => 0);
	let c = -1;
	for (const p of r.ordering) {
		if (r.reachability[p] > eps && r.coreDistances[p] <= eps) c++;
		labels[p] = c;
	}
	r.ordering.forEach((p) => {
		if (r.reachability[p] > eps && !(r.coreDistances[p] <= eps)) labels[p] = -1;
	});
	return labels;
}

/** Steep regions of the plot, as in sklearn `_extend_region`. */
function extendRegion(steep: boolean[], xward: boolean[], start: number, minSamples: number) {
	let nonXward = 0;
	let end = start;
	for (let i = start; i < steep.length; i++) {
		if (steep[i]) {
			nonXward = 0;
			end = i;
		} else if (!xward[i]) {
			nonXward++;
			if (nonXward > minSamples) break;
		} else return end;
	}
	return end;
}

/**
 * ξ extraction (sklearn `cluster_optics_xi` with predecessor correction): a cluster starts at a
 * steep drop of the plot (by at least a fraction ξ) and ends at a matching steep rise. Returns the
 * cluster hierarchy as [start, end] positions in the ordering (inner clusters first, as sklearn)
 * and the labels, which take the first clusters that do not overlap one already labelled
 * (`clusterLabels`: the label each hierarchy cluster got, −1 if it overlapped).
 */
export function opticsXi(
	r: OpticsResult,
	minSamples: number,
	xi = 0.05,
	minClusterSize = minSamples
): { labels: number[]; clusters: [number, number][]; clusterLabels: number[] } {
	const { ordering } = r;
	const plot = [...ordering.map((p) => r.reachability[p]), Infinity];
	const pred = ordering.map((p) => r.predecessor[p]);
	const n = ordering.length;
	const comp = 1 - xi;
	const ratio = Array.from({ length: n }, (_, i) => plot[i] / plot[i + 1]);
	const steepUp = ratio.map((q) => q <= comp);
	const steepDown = ratio.map((q) => q >= 1 / comp);
	const down = ratio.map((q) => q > 1);
	const up = ratio.map((q) => q < 1);

	type Sda = { start: number; end: number; mib: number };
	let sdas: Sda[] = [];
	const clusters: [number, number][] = [];
	let index = 0;
	let mib = 0;
	const filter = (m: number) => {
		if (!Number.isFinite(m)) return [];
		const kept = sdas.filter((s) => m <= plot[s.start] * comp);
		for (const s of kept) s.mib = Math.max(s.mib, m);
		return kept;
	};
	const correct = (s: number, e: number): [number, number] | null => {
		while (s < e) {
			if (plot[s] > plot[e]) return [s, e];
			const pe = pred[e];
			for (let i = s; i < e; i++) if (pe === ordering[i]) return [s, e];
			e--;
		}
		return null;
	};
	for (let steep = 0; steep < n; steep++) {
		if (!(steepUp[steep] || steepDown[steep]) || steep < index) continue;
		for (let i = index; i <= steep; i++) mib = Math.max(mib, plot[i]);
		sdas = filter(mib);
		if (steepDown[steep]) {
			const end = extendRegion(steepDown, up, steep, minSamples);
			sdas.push({ start: steep, end, mib: 0 });
			index = end + 1;
			mib = plot[index];
		} else {
			const uStart = steep;
			const uEnd = extendRegion(steepUp, down, uStart, minSamples);
			index = uEnd + 1;
			mib = plot[index];
			const found: [number, number][] = [];
			for (const D of sdas) {
				let cs = D.start;
				let ce = uEnd;
				if (plot[ce + 1] * comp < D.mib) continue;
				const dMax = plot[D.start];
				if (dMax * comp >= plot[ce + 1]) {
					while (plot[cs + 1] > plot[ce + 1] && cs < D.end) cs++;
				} else if (plot[ce + 1] * comp >= dMax) {
					while (plot[ce - 1] > dMax && ce > uStart) ce--;
				}
				const c = correct(cs, ce);
				if (!c) continue;
				[cs, ce] = c;
				if (ce - cs + 1 < minClusterSize || cs > D.end || ce < uStart) continue;
				found.push([cs, ce]);
			}
			clusters.push(...found.reverse());
		}
	}

	const byPosition = ordering.map(() => -1);
	let label = 0;
	const clusterLabels = clusters.map(([s, e]) => {
		if (byPosition.slice(s, e + 1).some((l) => l !== -1)) return -1;
		for (let i = s; i <= e; i++) byPosition[i] = label;
		return label++;
	});
	const labels = ordering.map(() => -1);
	ordering.forEach((p, i) => (labels[p] = byPosition[i]));
	return { labels, clusters, clusterLabels };
}
