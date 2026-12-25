/**
 * Second example of the activations module: a sprinkler waters a circle in a square lawn. A
 * network with k hidden units draws k lines; the output neuron combines them. One unit gives a
 * half-plane, two a band, three the first closed region (a rounded triangle).
 *
 * You mode: each hidden unit is a line through two handles, a steep sigmoid that is on to the left
 * of A → B, and the output neuron is on where all k units are on (an AND). Algorithm mode trains
 * the same architecture from a seeded Glorot start.
 */
import { createRng } from '#lib/ml/rng.ts';
import {
	initMlp,
	mlpAccuracy,
	targetRows,
	trainPath,
	type Activation,
	type Mlp,
	type TrainStep
} from '#lib/ml/nn.ts';
import { sprinklerTest, sprinklerTrain } from '#lib/data/neural.ts';

export const MAX_UNITS = 6;
export const START_SEEDS = [1, 2, 3, 4, 5, 6];
export const EPOCHS = 500;
export const LEARNING_RATE = 0.1;
/** Steepness of your hidden units, per metre from their line. */
export const HAND_STEEPNESS = 4;
/** Weight of each hidden unit in your output neuron; its bias is −OUT_WEIGHT · (k − ½). */
export const OUT_WEIGHT = 8;

export const X = sprinklerTrain.map((p) => [p.x1, p.x2]);
export const labels = sprinklerTrain.map((p) => p.label);
export const Y = targetRows('logistic', labels);
export const Xtest = sprinklerTest.map((p) => [p.x1, p.x2]);
export const labelsTest = sprinklerTest.map((p) => p.label);

export interface Pt {
	x: number;
	y: number;
}
/** One hidden unit as a line from a to b; the unit is on to the left of a → b. */
export interface HandLine {
	a: Pt;
	b: Pt;
}

/**
 * The start of the You mode: the sides of a regular k-gon, too small and off-centre, so there is
 * something to do. (For k = 1 a single line, for k = 2 a band.)
 */
export function defaultLines(k: number): HandLine[] {
	const c = { x: -0.8, y: -0.6 };
	const apothem = 2;
	const half = 1.5;
	return Array.from({ length: k }, (_, j) => {
		const th = Math.PI / 2 + (2 * Math.PI * j) / k;
		const n = { x: Math.cos(th), y: Math.sin(th) };
		const t = { x: -n.y, y: n.x };
		const p = { x: c.x + apothem * n.x, y: c.y + apothem * n.y };
		const r = (v: number) => Math.round(v * 10) / 10;
		return {
			a: { x: r(p.x - half * t.x), y: r(p.y - half * t.y) },
			b: { x: r(p.x + half * t.x), y: r(p.y + half * t.y) }
		};
	});
}

/** Your lines as a real network: sigmoid hidden units, the output an AND of all of them. */
export function handNet(lines: readonly HandLine[]): Mlp {
	const k = lines.length;
	const W: number[][] = [[], []];
	const b: number[] = [];
	for (const { a, b: e } of lines) {
		const dx = e.x - a.x;
		const dy = e.y - a.y;
		const len = Math.hypot(dx, dy) || 1;
		// left normal of a → b
		const nx = -dy / len;
		const ny = dx / len;
		W[0].push(HAND_STEEPNESS * nx);
		W[1].push(HAND_STEEPNESS * ny);
		b.push(-HAND_STEEPNESS * (nx * a.x + ny * a.y));
	}
	return {
		activation: 'logistic',
		output: 'logistic',
		layers: [
			{ W, b },
			{ W: lines.map(() => [OUT_WEIGHT]), b: [-OUT_WEIGHT * (k - 0.5)] }
		]
	};
}

export type AlgoActivation = Extract<Activation, 'logistic' | 'tanh' | 'relu'>;

export const startNet = (k: number, activation: AlgoActivation, seed: number): Mlp =>
	initMlp([2, k, 1], activation, 'logistic', createRng(seed));

export interface Run {
	path: TrainStep[];
	train: number;
	test: number;
}

const cache = new Map<string, Run>();

/** Train k hidden units from start `seed` (full batch, Adam); cached, so the chart and the playback share runs. */
export function trainRun(k: number, activation: AlgoActivation, seed: number): Run {
	const key = `${activation}-${k}-${seed}`;
	let run = cache.get(key);
	if (!run) {
		const path = trainPath(startNet(k, activation, seed), X, Y, {
			optimizer: { kind: 'adam', learningRate: LEARNING_RATE },
			epochs: EPOCHS
		});
		const net = path[EPOCHS].net;
		run = { path, train: mlpAccuracy(net, X, labels), test: mlpAccuracy(net, Xtest, labelsTest) };
		cache.set(key, run);
	}
	return run;
}

export const hasRun = (k: number, activation: AlgoActivation, seed: number) =>
	cache.has(`${activation}-${k}-${seed}`);

/** The line a·x + b·y + c = 0 clipped to the box, as two end points (or none). */
export function clipLine(
	a: number,
	b: number,
	c: number,
	[x0, x1]: readonly number[],
	[y0, y1]: readonly number[]
): Pt[] {
	const pts: Pt[] = [];
	if (Math.abs(b) > 1e-9)
		for (const x of [x0, x1]) {
			const y = -(c + a * x) / b;
			if (y >= y0 - 1e-9 && y <= y1 + 1e-9) pts.push({ x, y });
		}
	if (Math.abs(a) > 1e-9)
		for (const y of [y0, y1]) {
			const x = -(c + b * y) / a;
			if (x > x0 + 1e-9 && x < x1 - 1e-9) pts.push({ x, y });
		}
	return pts.length >= 2 ? [pts[0], pts[pts.length - 1]] : [];
}
