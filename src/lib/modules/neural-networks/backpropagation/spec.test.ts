import { describe, expect, it } from 'vitest';
import { expectClose, fx } from '#lib/ml/testing.ts';
import type { Activation } from '#lib/ml/nn.ts';
import {
	chainSteps,
	gradStep,
	gradVector,
	layerGradientSize,
	paramRefs,
	runChain,
	type Chain
} from './spec.ts';

const { x, t, v, cases } = fx.backpropChain;
const chain = (activation: Activation): Chain => ({ sizes: [2, 2, 2, 1], activation, x, t, v0: v });

describe('backprop walkthrough helpers', () => {
	it('orders the parameters like the single-layer example (W row by row, then biases)', () => {
		const refs = paramRefs([2, 2, 1]);
		expect(refs.map((r) => `${r.layer}${r.kind}${r.from}${r.to}`)).toEqual([
			'0W00',
			'0W01',
			'0W10',
			'0W11',
			'0b-10',
			'0b-11',
			'1W00',
			'1W10',
			'1b-10'
		]);
		expect(paramRefs([2, 2, 2, 1])).toHaveLength(15);
	});

	it('steps through 2-2-1 in 8 steps and 2-2-2-1 in 11', () => {
		const s1 = chainSteps(2);
		expect(s1.map((s) => s.kind)).toEqual([
			'start',
			'forward',
			'forward',
			'deltaOut',
			'grad',
			'delta',
			'grad',
			'update'
		]);
		expect([gradStep(s1, 1), gradStep(s1, 0)]).toEqual([4, 6]);
		const s2 = chainSteps(3);
		expect(s2).toHaveLength(11);
		expect([2, 1, 0].map((l) => gradStep(s2, l))).toEqual([5, 7, 9]);
	});

	for (const c of cases) {
		it(`2-2-2-1 gradients match sklearn's _backprop (${c.activation})`, () => {
			const bp = runChain(chain(c.activation as Activation), v);
			expectClose(bp.loss, c.loss, 1e-12);
			const expected = c.grads.flatMap((g) => [...g.W.flat(), ...g.b]);
			gradVector(bp).forEach((g, k) => expectClose(g, expected[k], 1e-10, 1e-14));
		});
	}

	it('sigmoids shrink the gradient layer by layer, ReLU much less', () => {
		const share = (a: Activation) => {
			const s = layerGradientSize(runChain(chain(a), v));
			return s.map((x) => x / s[2]);
		};
		const sig = share('logistic');
		const relu = share('relu');
		expect(sig[1]).toBeCloseTo(0.153, 3);
		expect(sig[0]).toBeCloseTo(0.0315, 4);
		expect(relu[1]).toBeCloseTo(0.469, 3);
		expect(relu[0]).toBeCloseTo(0.379, 3);
	});
});
