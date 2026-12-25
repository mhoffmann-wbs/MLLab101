import { describe, expect, it } from 'vitest';
import { mlpAccuracy, predictOutput } from '#lib/ml/nn.ts';
import { sprinklerTest, sprinklerTrain } from '#lib/data/neural.ts';
import { defaultLines, handNet, labels, labelsTest, trainRun, X, Xtest } from './circle.ts';

const pct = (v: number) => Math.round(v * 100);

describe('sprinkler example', () => {
	it('has 100 training sensors (43 wet) and 200 test sensors', () => {
		expect(sprinklerTrain).toHaveLength(100);
		expect(sprinklerTest).toHaveLength(200);
		expect(labels.filter((l) => l === 1)).toHaveLength(43);
	});

	it('your lines become a network that is on left of a → b and on where all units are on', () => {
		// a square of side 6 around the sprinkler, sides counter-clockwise
		const c = [
			{ x: 3, y: -3 },
			{ x: 3, y: 3 },
			{ x: -3, y: 3 },
			{ x: -3, y: -3 }
		];
		const net = handNet(c.map((a, j) => ({ a, b: c[(j + 1) % 4] })));
		expect(predictOutput(net, [0, 0])[0]).toBeGreaterThan(0.95);
		expect(predictOutput(net, [4, 0])[0]).toBeLessThan(0.05);
		expect(predictOutput(net, [2.5, 2.5])[0]).toBeGreaterThan(0.5);
	});

	it('the default lines are no solution', () => {
		const net = handNet(defaultLines(3));
		expect(pct(mlpAccuracy(net, X, labels))).toBe(78);
		expect(pct(mlpAccuracy(net, Xtest, labelsTest))).toBe(76);
	});

	it('one unit draws a half-plane, two a band, three a closed region (tanh, start 1)', () => {
		const acc = [1, 2, 3, 6].map((k) => {
			const r = trainRun(k, 'tanh', 1);
			return [pct(r.train), pct(r.test)];
		});
		expect(acc).toEqual([
			[67, 53],
			[84, 62],
			[99, 89],
			[100, 88]
		]);
	});

	it('three tanh units from start 6 get stuck at a band', () => {
		const r = trainRun(3, 'tanh', 6);
		expect(pct(r.train)).toBe(84);
		expect(r.path.at(-1)!.loss).toBeCloseTo(0.324, 3);
	});
});
