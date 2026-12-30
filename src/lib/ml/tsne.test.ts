import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { SHAPE_CSV, shapeCsv, swissRoll, trefoil, tsneShapes } from '#lib/data/clusters.ts';
import { createRng } from './rng.ts';
import { fitKMeans, silhouette } from './kmeans.ts';
import { fitPca, pcaTransform } from './pca.ts';
import { expectClose, fx } from './testing.ts';
import {
	affinities,
	loopBreaks,
	randomStart,
	bestMapScale,
	nearestNeighbourAgreement,
	flatMap,
	forces,
	klDivergence,
	klGradient,
	mapProbabilities,
	tsne,
	tsnePath,
	neighboursKept,
	TsneRunner,
	unflatMap
} from './tsne.ts';

describe('t-SNE against sklearn (exact method)', () => {
	for (const c of fx.tsne) {
		const aff = affinities(c.X, c.perplexity);
		const n = c.X.length;

		it(`${c.name}: joint probabilities P`, () => {
			let sum = 0;
			for (let i = 0; i < n; i++)
				for (let j = 0; j < n; j++) {
					if (i === j) continue;
					expectClose(aff.P[i * n + j], c.P[i][j], 1e-9, 1e-15);
					sum += aff.P[i * n + j];
				}
			expectClose(sum, 1, 1e-9);
		});

		it(`${c.name}: every row's Gaussian has the chosen perplexity`, () => {
			for (let i = 0; i < n; i++) {
				let h = 0;
				for (let j = 0; j < n; j++) {
					const p = aff.conditional[i * n + j];
					if (p > 0) h -= p * Math.log(p);
				}
				expectClose(Math.exp(h), c.perplexity, 1e-4);
			}
		});

		it(`${c.name}: KL divergence and gradient of a given map`, () => {
			const { kl, grad } = klGradient(aff, flatMap(c.Y));
			expectClose(kl, c.kl, 1e-9);
			c.grad.forEach(([gx, gy], i) => {
				expectClose(grad[2 * i], gx, 1e-8, 1e-12);
				expectClose(grad[2 * i + 1], gy, 1e-8, 1e-12);
			});
		});

		it(`${c.name}: the first 10 iterations step for step`, () => {
			const run = new TsneRunner(aff, flatMap(c.init));
			for (let k = 0; k < 10; k++) run.step();
			c.first10.forEach(([x, y], i) => {
				expectClose(run.Y[2 * i], x, 1e-8, 1e-12);
				expectClose(run.Y[2 * i + 1], y, 1e-8, 1e-12);
			});
		});

		for (const r of c.runs)
			if (r.learningRate === 'auto')
				// sklearn's own run is chaotic here (a 1e-10 nudge of the start moves the map by tens of
				// units), so only the quality of the final map can be compared
				it(`${c.name}: a full run with sklearn's defaults reaches a similar KL`, () => {
					const last = tsnePath(aff, flatMap(c.init), { every: 1000 }).at(-1)!;
					expect(last.iter).toBe(r.nIter + 1);
					expectClose(last.kl, r.kl, 0.25);
				});
			else
				it(`${c.name}: a full run with learning rate ${r.learningRate} matches sklearn`, () => {
					const last = tsnePath(aff, flatMap(c.init), {
						learningRate: Number(r.learningRate),
						every: 1000
					}).at(-1)!;
					expect(last.iter).toBe(r.nIter + 1);
					expect(last.stopped).toBe(last.iter < 1000 ? 'no-progress' : 'max-iter');
					r.embedding.forEach(([x, y], i) => {
						expectClose(last.Y[2 * i], x, 1e-4, 1e-4);
						expectClose(last.Y[2 * i + 1], y, 1e-4, 1e-4);
					});
					expectClose(last.kl, r.kl, 1e-4);
				});
	}
});

describe('t-SNE pieces', () => {
	const c = fx.tsne[0];
	const aff = affinities(c.X, c.perplexity);
	const Y = flatMap(c.Y);

	it('Q sums to 1 and only depends on distances', () => {
		const { Q } = mapProbabilities(Y);
		expectClose(
			Q.reduce((s, v) => s + v, 0),
			1,
			1e-12
		);
		const turned = Y.map((v, k) => (k % 2 === 0 ? -Y[k + 1] + 5 : Y[k - 1] - 3));
		expectClose(klDivergence(aff, turned), klDivergence(aff, Y), 1e-10);
	});

	it('the forces are the negative gradient, split into pull and push', () => {
		const { attract, repel } = forces(aff, Y);
		const { grad } = klGradient(aff, Y);
		for (let k = 0; k < grad.length; k++) expectClose(attract[k] + repel[k], -grad[k], 1e-9, 1e-12);
	});

	it('the gradient matches finite differences', () => {
		const { grad } = klGradient(aff, Y);
		const h = 1e-6;
		for (const k of [0, 5, 13]) {
			const up = Float64Array.from(Y);
			const down = Float64Array.from(Y);
			up[k] += h;
			down[k] -= h;
			expectClose(grad[k], (klDivergence(aff, up) - klDivergence(aff, down)) / (2 * h), 1e-5, 1e-8);
		}
	});

	it('the runner switches phase after 250 iterations and lowers the KL', () => {
		const run = new TsneRunner(aff, flatMap(c.init));
		expect(run.learningRate).toBe(50);
		const start = run.state().kl;
		for (let i = 0; i < 250; i++) run.step();
		expect(run.exaggerated).toBe(false);
		expect(run.iter).toBe(250);
		while (run.step());
		expect(run.state().kl).toBeLessThan(start);
	});

	it('the ModelSpec scores maps with the same KL', () => {
		const fitted = tsne.fit(aff);
		expect(tsne.loss(fitted, aff)).toBeLessThan(tsne.loss(Y, aff));
		expect(tsne.path!(aff, Y, { maxIter: 10 })).toHaveLength(11);
	});

	it('rejects a perplexity as large as the number of points', () => {
		expect(() => affinities(c.X, c.X.length)).toThrow();
	});

	it('the best scale of a map is where stretching it no longer helps', () => {
		const shrunk = tsne.fit(aff).map((v) => v * 0.3);
		const c0 = bestMapScale(aff, shrunk);
		expect(c0).toBeGreaterThan(2);
		const at = (f: number) =>
			klDivergence(
				aff,
				shrunk.map((v) => v * c0 * f)
			);
		expect(at(1)).toBeLessThan(at(1.01));
		expect(at(1)).toBeLessThan(at(0.99));
	});

	it('nearest-neighbour agreement counts points whose nearest neighbour shares the label', () => {
		const pts = [
			[0, 0],
			[1, 0],
			[10, 0],
			[11, 0],
			[5.4, 0]
		];
		// 0↔1 (a, a) agree, 10↔11 (b, a) disagree, 5.4's nearest is 1 (label a) but it is b
		expect(nearestNeighbourAgreement(pts, [0, 0, 1, 0, 1])).toBeCloseTo(2 / 5);
	});
	it('nearest-neighbour agreement breaks ties like a plain double loop (first nearest wins)', () => {
		const rng = createRng(3);
		const pts = Array.from({ length: 80 }, () => [
			Math.floor(rng.next() * 4),
			Math.floor(rng.next() * 4)
		]);
		const labels = pts.map(() => Math.floor(rng.next() * 3));
		let same = 0;
		pts.forEach((a, i) => {
			let best = Infinity;
			let label = -1;
			pts.forEach((b, j) => {
				const d = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;
				if (j !== i && d < best) [best, label] = [d, labels[j]];
			});
			if (label === labels[i]) same++;
		});
		expect(nearestNeighbourAgreement(pts, labels)).toBe(same / pts.length);
	});
});

describe('what the map hides', () => {
	// sklearn TSNE(method="exact", init="pca") on the same points gives close values: sizes 0.93 at
	// perplexity 30 (input 7.97); distances 2.11 at 30 and 3.51 at 100 (input 3.98), all with max_iter 5000
	const run = (X: number[][], perplexity: number) => {
		const pm = pcaTransform(fitPca(X), X, 2);
		const m = pm.reduce((s, r) => s + r[0], 0) / pm.length;
		const sd = Math.sqrt(pm.reduce((s, r) => s + (r[0] - m) ** 2, 0) / pm.length);
		const r = new TsneRunner(
			affinities(X, perplexity),
			flatMap(pm.map(([a, b]) => [(a / sd) * 1e-4, (b / sd) * 1e-4])),
			{ maxIter: 5000 }
		);
		while (r.step());
		return unflatMap(r.Y);
	};
	const centre = (P: number[][], idx: number[]) =>
		[0, 1].map((d) => idx.reduce((s, i) => s + P[i][d], 0) / idx.length);
	const members = (group: number[], g: number) => group.flatMap((v, i) => (v === g ? [i] : []));

	it('makes a tight and a ten times wider group about the same size', () => {
		const { X, group } = tsneShapes.sizes;
		const spread = (P: number[][], g: number) => {
			const idx = members(group, g);
			const c = centre(P, idx);
			return idx.reduce((s, i) => s + Math.hypot(P[i][0] - c[0], P[i][1] - c[1]), 0) / idx.length;
		};
		expect(spread(X, 1) / spread(X, 0)).toBeCloseTo(7.97, 2);
		const Y = run(X, 30);
		expect(spread(Y, 1) / spread(Y, 0)).toBeLessThan(1.3);
	});

	it('spaces three groups almost evenly unless the perplexity is large', () => {
		const { X, group } = tsneShapes.distances;
		const gap = (P: number[][]) => {
			const [a, b, c] = [0, 1, 2].map((g) => centre(P, members(group, g)));
			return Math.hypot(b[0] - c[0], b[1] - c[1]) / Math.hypot(a[0] - b[0], a[1] - b[1]);
		};
		expect(gap(X)).toBeCloseTo(3.98, 2);
		expect(gap(run(X, 5))).toBeLessThan(1.3);
		expect(gap(run(X, 30))).toBeLessThan(2.6);
		expect(gap(run(X, 100))).toBeGreaterThan(3);
	});

	it('keeps the neighbours on a Swiss roll that PCA folds together', () => {
		// sklearn: PCA keeps 49 % of the 10 nearest sheet neighbours, TSNE(perplexity=30) 85 %
		const X = swissRoll.X as number[][];
		expect(neighboursKept(swissRoll.sheet, pcaTransform(fitPca(X), X, 2), 10)).toBeCloseTo(0.49, 2);
		expect(neighboursKept(swissRoll.sheet, run(X, 30), 10)).toBeGreaterThan(0.8);
	});

	it('spaces groups of 200 evenly even at perplexity 100', () => {
		// sklearn: 0.99 / 1.0 / 1.01 at 5 / 30 / 100 (input 4.0)
		const { X, group } = tsneShapes.distances200;
		const gap = (P: number[][]) => {
			const [a, b, c] = [0, 1, 2].map((g) => centre(P, members(group, g)));
			return Math.hypot(b[0] - c[0], b[1] - c[1]) / Math.hypot(a[0] - b[0], a[1] - b[1]);
		};
		expect(gap(X)).toBeCloseTo(4.0, 1);
		expect(gap(run(X, 100))).toBeLessThan(1.3);
	}, 30_000);

	it('clumps 2-D noise at perplexity 5, but not 100-D noise', () => {
		// best K-Means silhouette; sklearn 0.54 (2-D) and 0.37 (100-D)
		const sil = (P: number[][]) => {
			let best = -1;
			for (let k = 2; k <= 8; k++)
				best = Math.max(best, silhouette(P, fitKMeans(P, k, { seed: 0, nInit: 10 }).labels));
			return best;
		};
		expect(sil(run(tsneShapes.noise.X, 5))).toBeGreaterThan(0.5);
		expect(sil(run(tsneShapes.noise100.X, 5))).toBeLessThan(0.45);
	});

	it('blows up a group inside a group and draws a ring around it at perplexity 50', () => {
		// spread outer ÷ inner: input 49.6, sklearn 2.4 at 30 and 3.4 at 50
		const { X, group } = tsneShapes.nested;
		const dist = (a: number[], b: number[]) =>
			Math.sqrt(a.reduce((s, v, d) => s + (v - b[d]) ** 2, 0));
		const outer = members(group, 0);
		const inner = members(group, 1);
		const mean = (P: number[][], idx: number[]) =>
			P[0].map((_, d) => idx.reduce((s, i) => s + P[i][d], 0) / idx.length);
		const spread = (P: number[][], idx: number[]) => {
			const c = mean(P, idx);
			return idx.reduce((s, i) => s + dist(P[i], c), 0) / idx.length;
		};
		expect(spread(X, outer) / spread(X, inner)).toBeCloseTo(49.6, 1);
		const Y = run(X, 50);
		expect(spread(Y, outer) / spread(Y, inner)).toBeLessThan(5);
		const c = mean(Y, inner);
		expect(Math.min(...outer.map((i) => dist(Y[i], c)))).toBeGreaterThan(
			Math.max(...inner.map((i) => dist(Y[i], c)))
		);
	});

	it('tears the knot at perplexity 2, differently from run to run, and keeps it closed at 100', () => {
		// sklearn (random starts, max_iter 5000): 1, 0, 0, 0, 1 breaks at 2; 0 in every run at 30 and 100
		const X = trefoil.X as number[][];
		const fromRandom = (perplexity: number, seed: number) => {
			const rng = createRng(seed);
			const r = new TsneRunner(
				affinities(X, perplexity),
				randomStart(X.length, () => rng.normal()),
				{ maxIter: 5000 }
			);
			while (r.step());
			return unflatMap(r.Y);
		};
		const low = [1, 2, 3, 4, 5].map((s) => loopBreaks(X, fromRandom(2, s)));
		expect(Math.max(...low)).toBeGreaterThan(0);
		expect(new Set(low).size).toBeGreaterThan(1);
		expect(loopBreaks(X, X)).toBe(0);
		expect(loopBreaks(X, fromRandom(100, 1))).toBe(0);
	}, 30_000);

	it('serves the high-dimensional shapes to Python as the same numbers', () => {
		for (const [key, file] of Object.entries(SHAPE_CSV))
			expect(readFileSync(`static/data/${file}`, 'utf8')).toBe(
				shapeCsv(tsneShapes[key as keyof typeof SHAPE_CSV])
			);
	});

	it('says why a run stopped: all iterations, or no progress', () => {
		const aff = affinities(
			Array.from({ length: 12 }, (_, i) => [Math.cos(i), Math.sin(i), i / 4]),
			3
		);
		const full = tsnePath(aff, flatMap(Array.from({ length: 12 }, (_, i) => [i * 1e-4, 0])), {
			every: 1000
		});
		expect(full.at(-1)!.stopped).toBeDefined();
		expect(full.slice(0, -1).every((s) => s.stopped === undefined)).toBe(true);
		const short = tsnePath(aff, flatMap(Array.from({ length: 12 }, (_, i) => [i * 1e-4, 0])), {
			maxIter: 300,
			every: 1000
		}).at(-1)!;
		expect(short).toMatchObject({ iter: 300, stopped: 'max-iter' });
	});
});
