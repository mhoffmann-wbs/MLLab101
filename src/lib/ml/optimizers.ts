/**
 * Gradient-based optimisers with scikit-learn's update rules (`sklearn.neural_network.
 * _stochastic_optimizers`), on a flat parameter vector. They are used to train the MLP in
 * `nn.ts` and, on their own, to walk a 2-D loss surface.
 *
 * - sgd:      p ← p − η·g
 * - momentum: v ← μ·v − η·g;  p ← p + v
 * - nesterov: v ← μ·v − η·g;  p ← p + μ·v − η·g   (look-ahead form used by sklearn)
 * - adam:     m ← β₁m + (1−β₁)g;  s ← β₂s + (1−β₂)g²;
 *             p ← p − η·√(1−β₂ᵗ)/(1−β₁ᵗ) · m / (√s + ε)   (sklearn folds the bias correction into η)
 */
export type OptimizerKind = 'sgd' | 'momentum' | 'nesterov' | 'adam';

export interface OptimizerConfig {
	kind: OptimizerKind;
	learningRate: number;
	/** μ for momentum/nesterov (default 0.9, as in sklearn). */
	momentum?: number;
	beta1?: number;
	beta2?: number;
	epsilon?: number;
}

/** Velocity (momentum), first and second moments (Adam) and the step count t. */
export interface OptimizerState {
	t: number;
	v: number[];
	m: number[];
	s: number[];
}

export function initOptimizerState(size: number): OptimizerState {
	const zeros = () => new Array<number>(size).fill(0);
	return { t: 0, v: zeros(), m: zeros(), s: zeros() };
}

/** One update. Returns new parameters and state; the inputs are not changed. */
export function optimizerStep(
	cfg: OptimizerConfig,
	state: OptimizerState,
	params: readonly number[],
	grad: readonly number[]
): { params: number[]; state: OptimizerState } {
	const lr = cfg.learningRate;
	const n = params.length;
	const out = params.slice();
	if (cfg.kind === 'adam') {
		const b1 = cfg.beta1 ?? 0.9;
		const b2 = cfg.beta2 ?? 0.999;
		const eps = cfg.epsilon ?? 1e-8;
		const t = state.t + 1;
		const m = new Array<number>(n);
		const s = new Array<number>(n);
		const lrT = (lr * Math.sqrt(1 - b2 ** t)) / (1 - b1 ** t);
		for (let i = 0; i < n; i++) {
			m[i] = b1 * state.m[i] + (1 - b1) * grad[i];
			s[i] = b2 * state.s[i] + (1 - b2) * grad[i] * grad[i];
			out[i] -= (lrT * m[i]) / (Math.sqrt(s[i]) + eps);
		}
		return { params: out, state: { t, v: state.v, m, s } };
	}
	const mu = cfg.kind === 'sgd' ? 0 : (cfg.momentum ?? 0.9);
	const v = new Array<number>(n);
	for (let i = 0; i < n; i++) {
		v[i] = mu * state.v[i] - lr * grad[i];
		out[i] += cfg.kind === 'nesterov' ? mu * v[i] - lr * grad[i] : v[i];
	}
	return { params: out, state: { t: state.t + 1, v, m: state.m, s: state.s } };
}

/** `steps` updates from `start` on a function given by its gradient; returns all steps + 1 points. */
export function optimizePath(
	cfg: OptimizerConfig,
	gradient: (p: readonly number[]) => number[],
	start: readonly number[],
	steps: number
): number[][] {
	let p = start.slice();
	let state = initOptimizerState(p.length);
	const path = [p];
	for (let k = 0; k < steps; k++) {
		({ params: p, state } = optimizerStep(cfg, state, p, gradient(p)));
		path.push(p);
	}
	return path;
}
