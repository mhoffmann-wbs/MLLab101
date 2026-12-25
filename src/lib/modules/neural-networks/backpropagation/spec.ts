import { backprop, type Activation, type Backprop, type Mlp } from '#lib/ml/nn.ts';

/**
 * The backprop walkthrough for any small chain of fully connected layers: the parameters as one
 * flat vector (per layer: W row by row, then the biases, as sklearn's coefs_/intercepts_), the
 * steps of the walkthrough and which step reveals which gradient.
 */
export interface Chain {
	/** Layer sizes, inputs first, e.g. [2, 2, 1]. */
	sizes: number[];
	activation: Activation;
	x: number[];
	t: number;
	/** Start parameters as a flat vector. */
	v0: number[];
}

/** Where parameter k sits: a weight from unit `from` to unit `to`, or the bias of unit `to`. */
export interface ParamRef {
	layer: number;
	kind: 'W' | 'b';
	from: number;
	to: number;
}

export function paramRefs(sizes: readonly number[]): ParamRef[] {
	const refs: ParamRef[] = [];
	for (let l = 0; l + 1 < sizes.length; l++) {
		for (let i = 0; i < sizes[l]; i++)
			for (let j = 0; j < sizes[l + 1]; j++) refs.push({ layer: l, kind: 'W', from: i, to: j });
		for (let j = 0; j < sizes[l + 1]; j++) refs.push({ layer: l, kind: 'b', from: -1, to: j });
	}
	return refs;
}

export function chainNet(c: Pick<Chain, 'sizes' | 'activation'>, v: readonly number[]): Mlp {
	let k = 0;
	const layers = [];
	for (let l = 0; l + 1 < c.sizes.length; l++) {
		const W = Array.from({ length: c.sizes[l] }, () =>
			Array.from({ length: c.sizes[l + 1] }, () => v[k++])
		);
		const b = Array.from({ length: c.sizes[l + 1] }, () => v[k++]);
		layers.push({ W, b });
	}
	return { activation: c.activation, output: 'logistic', layers };
}

export const runChain = (c: Chain, v: readonly number[]): Backprop =>
	backprop(chainNet(c, v), c.x, [c.t]);

export const gradVector = (bp: Backprop): number[] =>
	bp.grads.flatMap((g) => [...g.W.flat(), ...g.b]);

/** The walkthrough: forward layer by layer, then δ and gradients from the output down, then one update. */
export type Step =
	| { kind: 'start' }
	| { kind: 'forward'; layer: number }
	| { kind: 'deltaOut' }
	| { kind: 'grad'; layer: number }
	/** δ of the units that weight layer `layer` feeds (a hidden column). */
	| { kind: 'delta'; layer: number }
	| { kind: 'update' };

export function chainSteps(nLayers: number): Step[] {
	const steps: Step[] = [{ kind: 'start' }];
	for (let l = 0; l < nLayers; l++) steps.push({ kind: 'forward', layer: l });
	steps.push({ kind: 'deltaOut' }, { kind: 'grad', layer: nLayers - 1 });
	for (let l = nLayers - 2; l >= 0; l--)
		steps.push({ kind: 'delta', layer: l }, { kind: 'grad', layer: l });
	steps.push({ kind: 'update' });
	return steps;
}

/** Index of the step that computes the gradients of weight layer `layer`. */
export const gradStep = (steps: readonly Step[], layer: number) =>
	steps.findIndex((s) => s.kind === 'grad' && s.layer === layer);

/** Mean |∂L/∂w| over the weights (not the biases) of each layer. */
export function layerGradientSize(bp: Backprop): number[] {
	return bp.grads.map((g) => {
		const w = g.W.flat();
		return w.reduce((s, x) => s + Math.abs(x), 0) / w.length;
	});
}

/** Lowest and highest loss when any one parameter moves by up to ±range (for a shared y axis). */
export function lossRange(chains: readonly Chain[], range: number, n = 51): [number, number] {
	let lo = Infinity;
	let hi = -Infinity;
	for (const c of chains)
		c.v0.forEach((_, k) => {
			for (let i = 0; i < n; i++) {
				const v = c.v0.slice();
				v[k] += -range + (2 * range * i) / (n - 1);
				const loss = runChain(c, v).loss;
				lo = Math.min(lo, loss);
				hi = Math.max(hi, loss);
			}
		});
	return [lo, hi];
}
