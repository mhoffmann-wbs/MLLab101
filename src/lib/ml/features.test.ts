import { describe, expect, it } from 'vitest';
import {
	atCheckout,
	bikeHours,
	DISTRICTS,
	districtFlats,
	flats,
	hourlyTemps,
	LISTING_FEATURES,
	listings,
	newLoans,
	pastLoans,
	placedFlats,
	loanApplicants,
	courierTrips,
	carpets,
	hotelStays,
	CONSTRUCT_TRAIN_SIZE,
	type ConstructData
} from '#lib/data/features.ts';
import { adjustedRandIndex, fitKMeans } from './kmeans.ts';
import {
	cyclicalEncode,
	cvMse,
	type Drop,
	forwardSelection,
	gradientDescentRaw,
	knnRegressLoo,
	maxStableLearningRate,
	minMaxScale,
	codesFromOrder,
	fitOneHot,
	fitTargetEncoder,
	type HandleUnknown,
	groupInfrequent,
	oneHot,
	ordinalEncode,
	permutations,
	type Smooth,
	targetEncode,
	targetEncodeCrossFit,
	polynomialFeatures,
	featureHash,
	murmurhash3_32,
	buildCv,
	buildScore,
	constructCandidates,
	fitBuildModel,
	searchConstructs,
	withConstructs,
	type BuildModel,
	type Construct,
	type Op,
	type Task
} from './features.ts';
import { fitLinear, mseLinear, predictRow } from './linear.ts';
import { growTreeSklearn, leafCount, nodesOf } from './tree.ts';
import { expectClose, fx } from './testing.ts';

const F = fx.features;
const closeMatrix = (a: number[][], b: number[][], rel = 1e-12, abs = 1e-12) => {
	expect(a.length).toBe(b.length);
	a.forEach((row, i) => row.forEach((v, j) => expectClose(v, b[i][j], rel, abs)));
};

describe('scaling', () => {
	it('min-max scales like MinMaxScaler, also on new data', () => {
		const fit = minMaxScale(F.minmax.X);
		closeMatrix(fit.Z, F.minmax.Z);
		closeMatrix(minMaxScale(F.minmax.X2, fit).Z, F.minmax.Z2);
	});

	it('leave-one-out KNN regression matches cross_val_predict', () => {
		for (const c of F.knnReg.cases) {
			const { pred } = knnRegressLoo(F.knnReg.X, F.knnReg.y, c.k);
			pred.forEach((v, i) => expectClose(v, c.pred[i], 1e-12));
		}
	});

	it('gradient descent on raw features follows the numpy loop', () => {
		const [b, ...w] = F.gd.start;
		for (const c of F.gd.cases) {
			const path = gradientDescentRaw(
				F.gd.X,
				F.gd.y,
				{ intercept: b, weights: w },
				{
					learningRate: c.learningRate,
					steps: 30
				}
			);
			path.forEach((m, s) => {
				const ref = c.path[s];
				[m.intercept, ...m.weights].forEach((v, j) => expectClose(v, ref[j], 1e-9, 1e-9));
			});
		}
	});

	it('finds the largest stable learning rate', () => {
		expectClose(maxStableLearningRate(F.gd.X), F.gd.maxLearningRate, 1e-8);
	});
	it('K-Means on centre and suburb flats flips from size to location with the distance unit', () => {
		// sklearn KMeans(2, n_init=50): km inertia 11506.0514 (ARI −0.013), m 22272517.2 (ARI 1),
		// StandardScaler 60.5497 (ARI 1); the flip lies between s = 7.3 and 7.45
		const P = placedFlats();
		const area = P.map((p) => p.area);
		const at = (s: number) =>
			fitKMeans(
				P.map((p) => [p.size, s * p.distance]),
				2,
				{ seed: 0, nInit: 50 }
			);
		expect(at(1).inertia).toBeCloseTo(11506.0514, 3);
		expect(adjustedRandIndex(area, at(1).labels)).toBeCloseTo(-0.013, 3);
		expect(at(1000).inertia).toBeCloseTo(22272517.2, 1);
		expect(adjustedRandIndex(area, at(1000).labels)).toBe(1);
		expect(adjustedRandIndex(area, at(7.3).labels)).toBeLessThan(0);
		expect(adjustedRandIndex(area, at(7.45).labels)).toBe(1);
	});
});

describe('encoding', () => {
	it('one-hot columns and the linear fit match sklearn, min-norm without drop', () => {
		for (const c of F.onehot.cases) {
			const { Z, names } = oneHot(F.onehot.district, F.onehot.categories, c.drop as Drop);
			expect(names.map((n) => `d_${n}`)).toEqual(c.names);
			closeMatrix(Z, c.Z);
			const m = fitLinear(
				F.onehot.size.map((s: number, i: number) => [s, ...Z[i]]),
				F.onehot.rent
			);
			m.weights.forEach((v, j) => expectClose(v, c.coef[j], 1e-8, 1e-8));
			expectClose(m.intercept, c.intercept, 1e-9);
		}
	});

	it('ordinal codes are looked up per category', () => {
		expect(ordinalEncode(['b', 'a', 'b'], { a: 0, b: 5 })).toEqual([5, 0, 5]);
		expect(() => ordinalEncode(['c'], { a: 0 })).toThrow();
	});

	it('one-hot with unknown categories ignored predicts like sklearn', () => {
		const c = F.onehotIgnore;
		const keep = (F.onehot.district as string[]).flatMap((d, i) => (c.keep[i] ? [i] : []));
		const { Z } = oneHot(
			keep.map((i) => F.onehot.district[i]),
			c.categories
		);
		const m = fitLinear(
			keep.map((i, r) => [F.onehot.size[i], ...Z[r]]),
			keep.map((i) => F.onehot.rent[i])
		);
		const Znew = oneHot(c.newDistrict, c.categories, 'none', 'ignore').Z;
		expect(() => oneHot(c.newDistrict, c.categories)).toThrow();
		c.newSize.forEach((s: number, r: number) =>
			expectClose(predictRow(m, [s, ...Znew[r]]), c.pred[r], 1e-8, 1e-8)
		);
	});

	it('rare categories are grouped like OneHotEncoder(min_frequency=k)', () => {
		const I = F.infrequent;
		for (const c of I.cases) {
			const g = groupInfrequent(I.x, I.categories, c.minFrequency);
			expect(g.categories.map((n) => `e_${n}`)).toEqual(c.names);
			expect(oneHot(I.x.map(g.map), g.categories).Z).toEqual(c.Z);
		}
		expect(groupInfrequent(['a', 'a'], ['a'], 2).categories).toEqual(['a']);
	});

	it('a fitted one-hot encoder handles unknown values like OneHotEncoder', () => {
		const I = F.infrequent;
		for (const c of I.auto) {
			const enc = fitOneHot(I.x, c.minFrequency, c.handleUnknown as HandleUnknown);
			expect(enc.columns.map((n) => `e_${n}`)).toEqual(c.names);
			if (c.Znew === null) expect(() => enc.transform(I.new)).toThrow(/unknown/);
			else expect(enc.transform(I.new)).toEqual(c.Znew);
		}
	});

	it('orders and their codes', () => {
		const ps = permutations(['a', 'b', 'c']);
		expect(ps.map((p) => p.join(''))).toEqual(['abc', 'acb', 'bac', 'bca', 'cab', 'cba']);
		expect(permutations([1, 2, 3, 4])).toHaveLength(24);
		expect(codesFromOrder(['b', 'a'])).toEqual({ b: 0, a: 1 });
	});

	it('target encoding (fixed and auto smoothing, cross-fitting) matches TargetEncoder', () => {
		const T = F.target;
		for (const c of T.cases) {
			const enc = fitTargetEncoder(T.x, T.y, c.smooth as Smooth);
			expectClose(enc.mean, c.mean, 1e-12);
			c.categories.forEach((cat: string, k: number) =>
				expectClose(enc.encodings[cat], c.encodings[k], 1e-10, 1e-10)
			);
			targetEncode(T.new, enc).forEach((v, i) => expectClose(v, c.new[i], 1e-10, 1e-10));
			targetEncodeCrossFit(T.x, T.y, c.smooth as Smooth).forEach((v, i) =>
				expectClose(v, c.crossFit[i], 1e-10, 1e-10)
			);
		}
	});
});

describe('cyclical encoding', () => {
	// sklearn LinearRegression on hourlyTemps(): test RMSE raw hour 2.9755, one-hot (24 fixed
	// categories) 2.0105, sin/cos 0.7167; sin/cos coef [-3.5698, -3.6149], intercept 14.1284
	const { train, test } = hourlyTemps();
	const y = train.map((r) => r.temp);
	const yt = test.map((r) => r.temp);
	const hours = Array.from({ length: 24 }, (_, h) => String(h));
	const encodings = {
		raw: (rs: typeof train) => rs.map((r) => [r.hour]),
		onehot: (rs: typeof train) =>
			oneHot(
				rs.map((r) => String(r.hour)),
				hours
			).Z,
		sincos: (rs: typeof train) =>
			cyclicalEncode(
				rs.map((r) => r.hour),
				24
			)
	};
	const testRmse = (enc: keyof typeof encodings) =>
		Math.sqrt(mseLinear(fitLinear(encodings[enc](train), y), encodings[enc](test), yt));

	it('puts hour 23 next to hour 0', () => {
		const [a, b] = cyclicalEncode([23, 0], 24);
		expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeCloseTo(2 * Math.sin(Math.PI / 24), 12);
	});

	it('matches sklearn for raw, one-hot and sin/cos hours', () => {
		expect(testRmse('raw')).toBeCloseTo(2.9755, 4);
		expect(testRmse('onehot')).toBeCloseTo(2.0105, 4);
		expect(testRmse('sincos')).toBeCloseTo(0.7167, 4);
		const m = fitLinear(encodings.sincos(train), y);
		expect(m.weights[0]).toBeCloseTo(-3.5698, 4);
		expect(m.weights[1]).toBeCloseTo(-3.6149, 4);
		expect(m.intercept).toBeCloseTo(14.1284, 4);
		// an hour without training readings gets the one-hot intercept
		expect(fitLinear(encodings.onehot(train), y).intercept).toBeCloseTo(14.4159, 4);
	});
});

describe('polynomial features', () => {
	it('match PolynomialFeatures (names, order, values)', () => {
		for (const c of F.poly.cases) {
			const r = polynomialFeatures(F.poly.X, c.degree, {
				interactionOnly: c.interactionOnly,
				includeBias: c.includeBias,
				names: ['a', 'b', 'c']
			});
			expect(r.names).toEqual(c.names);
			closeMatrix(r.Z, c.Z);
		}
	});

	it('a binary column squared duplicates itself; the fit is still sklearn’s', () => {
		const pb = F.polyBinary;
		const r = polynomialFeatures(
			pb.temp.map((t: number, i: number) => [t, pb.weekend[i]]),
			2,
			{ includeBias: false, names: ['t', 'w'] }
		);
		expect(r.names).toEqual(pb.names);
		const m = fitLinear(r.Z, pb.y);
		m.weights.forEach((v, j) => expectClose(v, pb.coef[j], 1e-7, 1e-7));
		expectClose(m.intercept, pb.intercept, 1e-8);
	});
});

describe('feature selection', () => {
	it('CV MSE matches cross_val_score', () => {
		const all = [0, 1, 2, 3, 4, 5];
		expectClose(cvMse(F.selection.X, F.selection.y, all), F.selection.cvAll, 1e-10);
		expectClose(cvMse(F.selection.X, F.selection.y, [0, 2, 4]), F.selection.cv024, 1e-10);
	});

	it('forward selection picks what SequentialFeatureSelector picks', () => {
		const path = forwardSelection(F.selection.X, F.selection.y);
		F.selection.masks.forEach((mask: number[], s: number) => {
			expect([...path[s].selected].sort((a, b) => a - b)).toEqual(mask);
		});
	});
});

describe('chapter datasets', () => {
	it('are deterministic and sized as documented', () => {
		expect(flats()).toEqual(flats());
		expect(flats()).toHaveLength(40);
		const d = districtFlats();
		expect(d).toHaveLength(40);
		for (const c of DISTRICTS) expect(d.filter((r) => r.district === c)).toHaveLength(10);
		expect(bikeHours()).toHaveLength(60);
		expect(listings()).toHaveLength(50);
		expect(pastLoans()).toHaveLength(120);
	});

	it('scaling changes which flats count as neighbours', () => {
		const f = flats();
		const X = f.map((r) => [r.size, r.distance]);
		const y = f.map((r) => r.rent);
		const raw = knnRegressLoo(X, y, 5).rmse;
		const metres = knnRegressLoo(
			X.map(([s, d]) => [s, d * 1000]),
			y,
			5
		).rmse;
		const scaled = knnRegressLoo(minMaxScale(X).Z, y, 5).rmse;
		expect(scaled).toBeLessThan(raw);
		expect(raw).toBeLessThan(metres);
	});

	it('forward selection on the listings stops being useful after the five real features', () => {
		const L = listings().slice(0, 30);
		const path = forwardSelection(
			L.map((r) => LISTING_FEATURES.map((k) => r[k])),
			L.map((r) => r.rent)
		);
		const best = path.reduce((b, s, i) => (s.score < path[b].score ? i : b), 0);
		expect(best).toBe(4);
		expect(path[4].selected.map((j) => LISTING_FEATURES[j]).sort()).toEqual(
			['age', 'balcony', 'distance', 'floor', 'size'].sort()
		);
	});

	it('reminders exist only for late loans and are unknown at checkout', () => {
		for (const l of pastLoans()) expect(l.reminders > 0).toBe(l.late === 1);
		for (const l of newLoans().map(atCheckout)) expect(l.reminders).toBe(0);
	});
});

describe('feature hashing', () => {
	const H = fx.hashing;
	it('murmurhash3_32 matches sklearn (signed, UTF-8 bytes, any seed)', () => {
		for (const { key, seed, h } of H.murmur) expect(murmurhash3_32(key, seed)).toBe(h);
	});
	it('featureHash matches FeatureHasher(input_type="dict") with and without alternate_sign', () => {
		for (const c of H.cases)
			expect(featureHash(H.rows as Record<string, string>[], c.nFeatures, c.alternateSign)).toEqual(
				c.X
			);
	});
});

describe('building new features', () => {
	const C = fx.construct;
	const modelOf = (c: { kind: string; maxDepth: number | null }): BuildModel =>
		c.kind === 'tree' ? { kind: 'tree', maxDepth: c.maxDepth! } : { kind: 'linear' };

	it('lists the candidates in the order of the fixture', () => {
		const cands = constructCandidates(3);
		expect(cands).toHaveLength(15);
		cands.forEach((c, i) =>
			expect(c).toEqual({
				a: C.cases[0].trials[i].a,
				op: C.cases[0].trials[i].op as Op,
				b: C.cases[0].trials[i].b
			})
		);
	});

	it('scores every construct by KFold(5) like cross_val_score', () => {
		for (const c of C.cases) {
			const task = c.task as Task;
			const y = task === 'classification' ? C.yClass : C.yReg;
			const model = modelOf(c);
			const s = searchConstructs(model, task, C.X, y);
			expectClose(s.raw, c.raw, 1e-9, 1e-9);
			s.trials.forEach((t, i) => expectClose(t.cv, c.trials[i].cv, 1e-9, 1e-9));
		}
	});

	it('fits on training rows and scores the test rows like sklearn', () => {
		for (const c of C.cases) {
			const task = c.task as Task;
			const y = task === 'classification' ? C.yClass : C.yReg;
			const X = withConstructs(C.X, [
				{ a: 0, op: task === 'classification' ? 'sub' : 'mul', b: 1 }
			]);
			const f = fitBuildModel(modelOf(c), task, X.slice(0, 40), y.slice(0, 40));
			expectClose(buildScore(f, task, X.slice(40), y.slice(40)), c.test, 1e-9, 1e-9);
		}
	});

	it('grows trees on dependent columns node by node like sklearn, ties included', () => {
		const T = C.tied;
		const X = T.X.map((r: number[]) => r.map(Math.fround));
		for (const t of T.trees) {
			const tree = growTreeSklearn(X, t.classification ? C.yClass : C.yReg, {
				criterion: t.classification ? 'gini' : 'squared_error',
				maxDepth: t.maxDepth as number
			});
			const nodes = nodesOf(tree);
			expect(nodes).toHaveLength(t.n.length);
			nodes.forEach((node, k) => {
				expect(node.n).toBe(t.n[k]);
				expectClose(node.impurity, t.impurity[k], 1e-9, 1e-12);
				if (t.feature[k] < 0) expect(node.left).toBeUndefined();
				else {
					expect(node.feature).toBe(t.feature[k]);
					expectClose(node.threshold!, t.threshold[k], 1e-12, 1e-12);
				}
			});
		}
	});

	it('drops the raw columns on request', () => {
		const X = [[1, 2, 3]];
		expect(withConstructs(X, [{ a: 1, op: 'div', b: 0 }], false)).toEqual([[2]]);
		expect(withConstructs(X, [{ a: 0, op: 'add', b: 2 }])).toEqual([[1, 2, 3, 4]]);
		expect(buildCv).toBeTypeOf('function');
	});
});

describe('building new features: the module’s story numbers', () => {
	// All checked against scikit-learn with the module's Python snippet (DecisionTree*(max_depth,
	// random_state=0), make_pipeline(StandardScaler(), LogisticRegression(alpha=1e-4)),
	// LinearRegression, cross_val_score(cv=KFold(5)) on the 80 training rows).
	const N = CONSTRUCT_TRAIN_SIZE;
	const story = (d: ConstructData, task: Task, model: BuildModel, cols: Construct[] = []) => {
		const f = fitBuildModel(model, task, withConstructs(d.X.slice(0, N), cols), d.y.slice(0, N));
		return { f, test: buildScore(f, task, withConstructs(d.X.slice(N), cols), d.y.slice(N)) };
	};
	const tree = (maxDepth: number): BuildModel => ({ kind: 'tree', maxDepth });
	const linear: BuildModel = { kind: 'linear' };

	it('loans: the tree needs income − costs, logistic regression does not', () => {
		const d = loanApplicants();
		expect(d.y.filter((v) => v === 1)).toHaveLength(65);
		expect(story(d, 'classification', tree(2)).test).toBeCloseTo(0.8, 12);
		const diff = story(d, 'classification', tree(2), [{ a: 0, op: 'sub', b: 1 }]);
		expect(diff.test).toBeCloseTo(0.95, 12);
		expect(leafCount(diff.f.tree!)).toBe(4);
		const s = searchConstructs(tree(2), 'classification', d.X.slice(0, N), d.y.slice(0, N));
		expect(s.raw).toBeCloseTo(0.65, 12);
		expect(s.trials[s.best].construct).toEqual({ a: 0, op: 'sub', b: 1 });
		expect(s.trials[s.best].cv).toBeCloseTo(0.925, 12);
		// logistic regression: 0.925 on the test rows with or without the difference
		expect(story(d, 'classification', linear).test).toBeCloseTo(0.925, 12);
		expect(story(d, 'classification', linear, [{ a: 0, op: 'sub', b: 1 }]).test).toBeCloseTo(
			0.925,
			12
		);
		const sl = searchConstructs(linear, 'classification', d.X.slice(0, N), d.y.slice(0, N));
		expect(sl.raw).toBeCloseTo(0.95, 12);
		expect(sl.improves).toBe(false);
	});

	it('courier: distance / speed brings the linear model to the noise level', () => {
		const d = courierTrips();
		expectClose(story(d, 'regression', linear).test, 6.625, 1e-3);
		expectClose(story(d, 'regression', linear, [{ a: 0, op: 'div', b: 1 }]).test, 1.263, 1e-3);
		const s = searchConstructs(linear, 'regression', d.X.slice(0, N), d.y.slice(0, N));
		expect(s.trials[s.best].construct).toEqual({ a: 0, op: 'div', b: 1 });
		expectClose(s.trials[s.best].cv, 1.431, 1e-3);
	});

	it('carpets: length · width, with or without the raw columns', () => {
		const d = carpets();
		expectClose(story(d, 'regression', linear).test, 70.303, 1e-4);
		expectClose(story(d, 'regression', linear, [{ a: 0, op: 'mul', b: 1 }]).test, 12.833, 1e-3);
		const only = fitBuildModel(
			linear,
			'regression',
			withConstructs(d.X.slice(0, N), [{ a: 0, op: 'mul', b: 1 }], false),
			d.y.slice(0, N)
		);
		expectClose(
			buildScore(
				only,
				'regression',
				withConstructs(d.X.slice(N), [{ a: 0, op: 'mul', b: 1 }], false),
				d.y.slice(N)
			),
			12.748,
			1e-3
		);
	});

	it('hotel: the tree is lost on two dates, the linear model gets the nights for free', () => {
		const d = hotelStays();
		expectClose(story(d, 'regression', tree(2)).test, 412.127, 1e-5);
		expectClose(story(d, 'regression', tree(2), [{ a: 0, op: 'sub', b: 1 }]).test, 99.706, 1e-4);
		expectClose(story(d, 'regression', tree(4), [{ a: 0, op: 'sub', b: 1 }]).test, 36.12, 1e-3);
		const raw = story(d, 'regression', linear);
		const nights = story(d, 'regression', linear, [{ a: 0, op: 'sub', b: 1 }]);
		expectClose(raw.test, 16.68, 1e-3);
		expectClose(nights.test, raw.test, 1e-9);
		const [wOut, wIn] = raw.f.linear!.weights;
		expect(wOut).toBeGreaterThan(80);
		expectClose(wIn, -wOut, 0.05);
		expect(searchConstructs(linear, 'regression', d.X.slice(0, N), d.y.slice(0, N)).improves).toBe(
			false
		);
	});
});
