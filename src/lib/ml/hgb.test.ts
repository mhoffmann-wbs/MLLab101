import { describe, expect, it } from 'vitest';
import { CITY_DISTRICTS, cityFlats } from '#lib/data/features.ts';
import { fitHgb, hgbStaged, scanCategories, type HgbNode } from './hgb.ts';
import { expectClose, fx } from './testing.ts';

const H = fx.hgb;

const preorder = (node: HgbNode, out: HgbNode[] = []) => {
	if (!node.left) return out;
	out.push(node);
	preorder(node.left, out);
	preorder(node.right!, out);
	return out;
};

describe('histogram gradient boosting (HistGradientBoostingRegressor)', () => {
	it('grows the same first tree and the same staged predictions', () => {
		for (const c of H.cases) {
			const m = fitHgb(H.X, H.y, {
				maxIter: 50,
				maxLeafNodes: c.maxLeafNodes,
				minSamplesLeaf: c.minSamplesLeaf,
				l2Regularization: c.l2,
				categorical: [false, c.categorical]
			});
			expectClose(m.baseline, c.baseline, 1e-12);
			const nodes = preorder(m.trees[0]);
			expect(nodes.length).toBe(c.tree0.length);
			nodes.forEach((nd, k) => {
				const ref = c.tree0[k];
				expect(nd.feature).toBe(ref.feature);
				expect(nd.n).toBe(ref.n);
				expectClose(nd.gain!, ref.gain, 1e-5);
				if (ref.leftCats) expect(nd.leftCats).toEqual(ref.leftCats);
				else expect(nd.threshold).toBe(ref.threshold);
			});
			const staged = hgbStaged(m, H.Xt);
			for (const [t, pred] of Object.entries(c.staged) as [string, number[]][])
				pred.forEach((p, i) => expectClose(staged[+t][i], p, 1e-6, 1e-6));
		}
	});

	it('sorts categories by G / (H + 10), leaves rare ones out and scans from both ends', () => {
		// three categories with support, one with 4 samples
		const scan = scanCategories([30, -60, 10, 5], [20, 30, 25, 4], {
			minSamplesLeaf: 20,
			value: 0
		});
		expect(scan.sorted.map((c) => c.bin)).toEqual([1, 2, 0]);
		expect(scan.lowSupport).toEqual([3]);
		// middle = 2 from the left, 1 from the right
		expect(scan.cuts.map((c) => [c.direction, c.left])).toEqual([
			[1, [1]],
			[1, [1, 2]],
			[-1, [0]]
		]);
		// gain at the root (value 0): G_L² / n_L + G_R² / n_R
		expectClose(scan.cuts[0].gain!, 60 ** 2 / 30 + 45 ** 2 / 49);
		expect(scan.best).toBe(0);
	});

	it('cityFlats: native splits beat ordinal codes and one-hot (sklearn test R²)', () => {
		// sklearn HistGradientBoostingRegressor(categorical_features=[False, True]) etc. on cityFlats():
		// test R² after 100 trees with max_leaf_nodes 2 / 31
		const { train, test } = cityFlats();
		const y = train.map((r) => r.rent);
		const yt = test.map((r) => r.rent);
		const K = CITY_DISTRICTS.length;
		const r2 = (p: number[]) => {
			const mean = yt.reduce((a, b) => a + b, 0) / yt.length;
			let ss = 0;
			let st = 0;
			yt.forEach((v, i) => {
				ss += (v - p[i]) ** 2;
				st += (v - mean) ** 2;
			});
			return 1 - ss / st;
		};
		const enc = {
			ordinal: (r: (typeof train)[number]) => [r.size, r.district],
			native: (r: (typeof train)[number]) => [r.size, r.district],
			onehot: (r: (typeof train)[number]) => [
				r.size,
				...Array.from({ length: K }, (_, k) => +(r.district === k))
			]
		};
		const expected = {
			2: { ordinal: 0.6257, native: 0.9385, onehot: 0.7737 },
			31: { ordinal: 0.8635, native: 0.9368, onehot: 0.9151 }
		};
		for (const leaves of [2, 31] as const)
			for (const name of ['ordinal', 'native', 'onehot'] as const) {
				const X = train.map(enc[name]);
				const m = fitHgb(X, y, {
					maxLeafNodes: leaves,
					categorical: X[0].map((_, j) => name === 'native' && j === 1)
				});
				const p = test.map((r) => hgbStaged(m, [enc[name](r)])[100][0]);
				expectClose(r2(p), expected[leaves][name], 0, 6e-5);
			}
	});
});
