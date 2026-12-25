import {
	initOptimizerState,
	optimizerStep,
	type OptimizerConfig,
	type OptimizerState
} from './optimizers.ts';
import type { Rng } from './rng.ts';

/**
 * A 2-D embedding learned from co-occurrence: one point e_i per category, and the model says that
 * category b shows up together with a in proportion to exp(−‖e_a − e_b‖²):
 *
 *   P(b | a) = exp(−‖e_a − e_b‖²) / Σ_{j ≠ a} exp(−‖e_a − e_j‖²)
 *
 * The loss is the mean −log P(b | a) over all observed pairs (a, b). It is the embedding layer of a
 * network (`nn.Embedding`) whose output layer reuses the same table through distances, as SNE does,
 * so that closeness on the map means "often together". Any map can be scored, yours or learned:
 * the loss only depends on distances, so rotating, mirroring or shifting a map changes nothing,
 * but stretching it does (larger distances = more confident predictions).
 */
export type Point2 = [number, number];
export type Pair = [a: number, b: number];

/** Every ordered pair (a, b), a ≠ b, of categories that appear together in a basket. */
export function pairsFromBaskets(baskets: readonly (readonly number[])[]): Pair[] {
	const pairs: Pair[] = [];
	for (const basket of baskets)
		for (const a of basket) for (const b of basket) if (a !== b) pairs.push([a, b]);
	return pairs;
}

/** P(· | a): probability of every category to appear with a (0 for a itself). */
export function neighbourProbabilities(E: readonly Point2[], a: number): number[] {
	const d = E.map(([x, y], j) => (j === a ? Infinity : (x - E[a][0]) ** 2 + (y - E[a][1]) ** 2));
	const m = Math.min(...d);
	const ex = d.map((v) => (v === Infinity ? 0 : Math.exp(-(v - m))));
	const s = ex.reduce((x, y) => x + y, 0);
	return ex.map((v) => v / s);
}

/** Mean −log P(b | a) over the pairs, and its gradient with respect to every point. */
export function mapLossGradient(
	E: readonly Point2[],
	pairs: readonly Pair[]
): { loss: number; grad: Point2[] } {
	const n = E.length;
	const grad: Point2[] = E.map(() => [0, 0]);
	// pairs with the same a share their softmax: group them
	const counts = E.map(() => new Array<number>(n).fill(0));
	for (const [a, b] of pairs) counts[a][b]++;
	let loss = 0;
	const N = pairs.length;
	for (let a = 0; a < n; a++) {
		const total = counts[a].reduce((x, y) => x + y, 0);
		if (!total) continue;
		const p = neighbourProbabilities(E, a);
		for (let j = 0; j < n; j++) {
			if (j === a) continue;
			if (counts[a][j]) loss -= counts[a][j] * Math.log(p[j]);
			// L = Σ_b c_ab·(d_ab + log Σ_j exp(−d_aj)) / N  ⇒  ∂L/∂d_aj = (c_aj − total·p_j) / N
			const g = (counts[a][j] - total * p[j]) / N;
			if (g === 0) continue;
			for (let c = 0; c < 2; c++) {
				const diff = 2 * (E[a][c] - E[j][c]) * g;
				grad[a][c] += diff;
				grad[j][c] -= diff;
			}
		}
	}
	return { loss: loss / N, grad };
}

export const mapLoss = (E: readonly Point2[], pairs: readonly Pair[]) =>
	mapLossGradient(E, pairs).loss;

/** Small random start, as an embedding layer is initialised (normal with sd 0.1). */
export function randomMap(n: number, rng: Rng, sd = 0.1): Point2[] {
	return Array.from({ length: n }, () => [rng.normal(0, sd), rng.normal(0, sd)]);
}

/** Every map from `start` on: `steps` optimiser updates on the full set of pairs. */
export function mapPath(
	start: readonly Point2[],
	pairs: readonly Pair[],
	optimizer: OptimizerConfig,
	steps: number
): Point2[][] {
	let params = start.flat();
	let state: OptimizerState = initOptimizerState(params.length);
	const toMap = (v: readonly number[]): Point2[] => start.map((_, i) => [v[2 * i], v[2 * i + 1]]);
	const path = [toMap(params)];
	for (let k = 0; k < steps; k++) {
		const { grad } = mapLossGradient(path[path.length - 1], pairs);
		({ params, state } = optimizerStep(optimizer, state, params, grad.flat()));
		path.push(toMap(params));
	}
	return path;
}

/** Categories ordered by distance from i (nearest first), without i. */
export function nearest(E: readonly Point2[], i: number): number[] {
	const d = (j: number) => (E[j][0] - E[i][0]) ** 2 + (E[j][1] - E[i][1]) ** 2;
	return E.map((_, j) => j)
		.filter((j) => j !== i)
		.sort((x, y) => d(x) - d(y));
}

/**
 * Rotate (or mirror) and shift `map` to lie as close as possible to `target` (least squares, no
 * scaling): scipy's `orthogonal_procrustes` on centred maps. Distances, and so the loss, stay the
 * same, so the learned map can be drawn on top of yours.
 */
export function alignMap(map: readonly Point2[], target: readonly Point2[]): Point2[] {
	const n = map.length;
	const mean = (P: readonly Point2[]): Point2 => [
		P.reduce((s, p) => s + p[0], 0) / n,
		P.reduce((s, p) => s + p[1], 0) / n
	];
	const [ax, ay] = mean(map);
	const [bx, by] = mean(target);
	// M = Aᵀ·B for the centred maps; the best orthogonal R maximises trace(Rᵀ·M)
	let m00 = 0;
	let m01 = 0;
	let m10 = 0;
	let m11 = 0;
	for (let i = 0; i < n; i++) {
		const [x, y] = [map[i][0] - ax, map[i][1] - ay];
		const [u, v] = [target[i][0] - bx, target[i][1] - by];
		m00 += x * u;
		m01 += x * v;
		m10 += y * u;
		m11 += y * v;
	}
	// best rotation: angle of (m00 + m11, m01 − m10); best reflection: angle of (m00 − m11, m01 + m10)
	const rotScore = Math.hypot(m00 + m11, m01 - m10);
	const refScore = Math.hypot(m00 - m11, m01 + m10);
	const R =
		rotScore >= refScore
			? (() => {
					const t = Math.atan2(m01 - m10, m00 + m11);
					return [
						[Math.cos(t), Math.sin(t)],
						[-Math.sin(t), Math.cos(t)]
					];
				})()
			: (() => {
					const t = Math.atan2(m01 + m10, m00 - m11);
					return [
						[Math.cos(t), Math.sin(t)],
						[Math.sin(t), -Math.cos(t)]
					];
				})();
	return map.map(([x, y]) => {
		const [cx, cy] = [x - ax, y - ay];
		return [cx * R[0][0] + cy * R[1][0] + bx, cx * R[0][1] + cy * R[1][1] + by] as Point2;
	});
}
