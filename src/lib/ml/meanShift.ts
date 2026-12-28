import { nearestCentroid, sqDistance } from './kmeans.ts';
import type { Matrix } from './linalg.ts';

/**
 * Mean shift with a flat kernel (sklearn `MeanShift(bin_seeding=False)`). Every seed is a window
 * of radius `bandwidth`; it moves to the mean of the points inside it until it moves less than
 * 0.001·bandwidth. The windows end on the density peaks (modes). Peaks closer than the bandwidth
 * to a stronger one (more points inside) are dropped, and every point joins its nearest peak.
 */
export interface SeedClimb {
	/** The window centre at the start and after every shift. */
	path: number[][];
	/** Points inside the final window (0 if the window was empty: no peak). */
	intensity: number;
}

export interface MeanShiftResult {
	/** The peaks that survive, strongest first. */
	centers: Matrix;
	/** Points inside each surviving peak's window. */
	intensities: number[];
	labels: number[];
}

/** Mean of the points within `bandwidth` of `c` (distance ≤ bandwidth), and how many there are. */
export function windowMean(X: Matrix, c: ArrayLike<number>, bandwidth: number) {
	const b2 = bandwidth * bandwidth;
	const p = c.length;
	const sum = new Array<number>(p).fill(0);
	let count = 0;
	for (const x of X)
		if (sqDistance(x, c) <= b2) {
			count++;
			for (let j = 0; j < p; j++) sum[j] += x[j];
		}
	return { mean: count ? sum.map((s) => s / count) : Array.from(c), count };
}

/** One window climbing from `seed`, as sklearn's `_mean_shift_single_seed`. */
export function climb(
	X: Matrix,
	seed: ArrayLike<number>,
	bandwidth: number,
	maxIter = 300
): SeedClimb {
	const stop = 1e-3 * bandwidth;
	let mean = Array.from(seed);
	const path = [mean];
	let intensity: number;
	for (let done = 0; ; done++) {
		const w = windowMean(X, mean, bandwidth);
		intensity = w.count;
		if (!w.count) break;
		const old = mean;
		mean = w.mean;
		path.push(mean);
		if (Math.sqrt(sqDistance(mean, old)) <= stop || done === maxIter) break;
	}
	return { path, intensity };
}

/**
 * sklearn's post-processing: sort the end points by intensity (then by coordinates), both
 * descending; walk down the list and drop every later peak within `bandwidth` of a kept one.
 */
export function mergePeaks(climbs: SeedClimb[], bandwidth: number) {
	const byKey = new Map<string, { center: number[]; intensity: number }>();
	for (const c of climbs) {
		if (!c.intensity) continue;
		const center = c.path.at(-1)!;
		byKey.set(center.join(','), { center, intensity: c.intensity });
	}
	const sorted = [...byKey.values()].sort((a, b) => {
		if (a.intensity !== b.intensity) return b.intensity - a.intensity;
		for (let j = 0; j < a.center.length; j++)
			if (a.center[j] !== b.center[j]) return b.center[j] - a.center[j];
		return 0;
	});
	const unique = sorted.map(() => true);
	const b2 = bandwidth * bandwidth;
	sorted.forEach((s, i) => {
		if (!unique[i]) return;
		sorted.forEach((t, j) => {
			if (sqDistance(s.center, t.center) <= b2) unique[j] = false;
		});
		unique[i] = true;
	});
	const kept = sorted.filter((_, i) => unique[i]);
	return { centers: kept.map((k) => k.center), intensities: kept.map((k) => k.intensity) };
}

/** Mean shift with every point as a seed (sklearn's default). */
export function meanShift(
	X: Matrix,
	bandwidth: number,
	seeds: Matrix = X
): MeanShiftResult & { climbs: SeedClimb[] } {
	const climbs = seeds.map((s) => climb(X, s, bandwidth));
	const { centers, intensities } = mergePeaks(climbs, bandwidth);
	return { centers, intensities, labels: X.map((x) => nearestCentroid(x, centers)), climbs };
}

/**
 * Where all windows are after 0, 1, 2, … shifts; a window that has stopped stays put. Frame t
 * of seed i is `climbs[i].path[min(t, last)]`.
 */
export function climbFrames(climbs: SeedClimb[]): Matrix[] {
	const steps = Math.max(...climbs.map((c) => c.path.length));
	return Array.from({ length: steps }, (_, t) =>
		climbs.map((c) => c.path[Math.min(t, c.path.length - 1)])
	);
}

/**
 * sklearn's `estimate_bandwidth(X, quantile)`: the mean, over all points, of the distance to the
 * farthest of its ⌊n·quantile⌋ nearest points (the point itself counts as the first).
 */
export function estimateBandwidth(X: Matrix, quantile = 0.3): number {
	const k = Math.max(1, Math.floor(X.length * quantile));
	let total = 0;
	for (const x of X) {
		const d = X.map((z) => sqDistance(x, z)).sort((a, b) => a - b);
		total += Math.sqrt(d[k - 1]);
	}
	return total / X.length;
}
