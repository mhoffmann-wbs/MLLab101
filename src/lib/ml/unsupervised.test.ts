import { describe, expect, it } from 'vitest';
import {
	densityFixes,
	densityGroups,
	heightWeight,
	riverSpeciesOf,
	riverSurvey,
	settlementHouses,
	settlementOf,
	placeOf,
	streetOf,
	streetStops,
	townVillageStops,
	ellipsoid3d,
	ELLIPSOID_SDS,
	FLAT_SDS
} from '#lib/data/clusters.ts';
import { dbscan, dbscanEvents, kDistances } from './dbscan.ts';
import { standardize } from './linear.ts';
import {
	bic,
	covEllipse,
	COV_TYPES,
	ellipseCov,
	emPath,
	fitGmm,
	fitGmmBest,
	fitGmmRestarts,
	nParameters,
	gmm,
	meanLogLikelihood,
	predictComponent,
	responsibilities,
	type Mixture
} from './gmm.ts';
import {
	clusterDistance,
	cutAtHeight,
	cutTree,
	dendrogramLayout,
	linkage,
	type Linkage
} from './hierarchical.ts';
import {
	adjustedRandIndex,
	assignLabels,
	elbowCurve,
	fitKMeans,
	inertia,
	kmeans,
	kmeansPath,
	lloyd,
	silhouette
} from './kmeans.ts';
import {
	adjustedMutualInfo,
	calinskiHarabasz,
	calinskiHarabaszParts,
	contingency,
	daviesBouldin,
	daviesBouldinParts,
	gapStatistic,
	homogeneityCompleteness,
	matchLabels,
	normalizedMutualInfo,
	randIndex,
	silhouetteParts,
	silhouetteSamples,
	uniformReferences,
	withNoise,
	withinSS
} from './clusterScores.ts';
import {
	anglesOf,
	cross,
	direction,
	fitPca,
	pcaTransform,
	perpendicular,
	planeVariance,
	projectedVariance,
	reconstructionMse,
	symmetricEigen,
	varianceAlong
} from './pca.ts';
import { createRng } from './rng.ts';
import { expectClose, fx } from './testing.ts';

const closeAll = (a: number[], b: number[], rel = 1e-9, abs = 1e-12) => {
	expect(a.length).toBe(b.length);
	a.forEach((v, i) => expectClose(v, b[i], rel, abs));
};
/** Labels renumbered by first appearance, so partitions compare regardless of numbering. */
const canonical = (labels: number[]) => {
	const ids = new Map<number, number>();
	return labels.map((l) => (ids.has(l) ? ids.get(l)! : (ids.set(l, ids.size), ids.size - 1)));
};

describe('k-means', () => {
	const { X, init } = fx.kmeans;

	it("Lloyd's algorithm from a fixed start matches sklearn", () => {
		const fit = lloyd(X, init);
		fit.centroids.forEach((c, k) => closeAll(c, fx.kmeans.centroids[k], 1e-12));
		expect(fit.labels).toEqual(fx.kmeans.labels);
		expectClose(inertia(X, fit.centroids), fx.kmeans.inertia, 1e-12);
	});

	it('the path alternates assign and update and ends on a stable assignment', () => {
		const path = kmeansPath(X, init);
		expect(path[0].phase).toBe('init');
		expect(path[0].labels.every((l) => l === -1)).toBe(true);
		path.slice(1).forEach((s, i) => expect(s.phase).toBe(i % 2 === 0 ? 'assign' : 'update'));
		const last = path.at(-1)!;
		expect(last.phase).toBe('assign');
		expect(last.labels).toEqual(path.at(-3)!.labels);
		expect(assignLabels(X, last.centroids)).toEqual(last.labels);
		// Inertia never rises between update steps
		const scores = path.filter((s) => s.phase === 'update').map((s) => inertia(X, s.centroids));
		scores.slice(1).forEach((v, i) => expect(v).toBeLessThanOrEqual(scores[i] + 1e-12));
		expect(kmeans.path({ X, k: 3 }, init)).toHaveLength(path.length);
	});

	it('inertia with hand-made labels scores that assignment, not the nearest centroid', () => {
		const labels = X.map(() => 0);
		expect(inertia(X, init, labels)).toBeGreaterThan(inertia(X, init));
	});

	it('k-means++ restarts reach the elbow inertias of sklearn', () => {
		// Up to k = 4 the optimum is clear-cut; beyond, restarts land in different local optima
		// (on this data sklearn's 20 restarts are not optimal either).
		const ours = elbowCurve(X, 6, { seed: 0, nInit: 50 });
		ours.slice(0, 4).forEach((v, i) => expectClose(v, fx.kmeans.elbow[i], 1e-9));
		ours.slice(4).forEach((v, i) => expect(v).toBeLessThanOrEqual(fx.kmeans.elbow[i + 4] * 1.02));
		expectClose(kmeans.loss(fitKMeans(X, 3).centroids, { X, k: 3 }), fx.kmeans.elbow[2], 1e-9);
	});

	it('adjusted Rand index matches adjusted_rand_score', () => {
		expectClose(adjustedRandIndex(fx.ari.a, fx.ari.b), fx.ari.ab, 1e-12);
		const c = fx.dbscan.cases;
		expectClose(adjustedRandIndex(c[2].labels, c[3].labels), fx.ari.dbscan, 1e-12);
		expectClose(adjustedRandIndex([0, 0, 0, 0, 0], [0, 0, 1, 1, 2]), fx.ari.single, 1e-12);
		expect(adjustedRandIndex([0, 0, 1, 1], [5, 5, 2, 2])).toBe(1);
	});

	it('silhouette matches silhouette_score', () => {
		expectClose(silhouette(X, fx.kmeans.labels), fx.kmeans.silhouette, 1e-12);
	});
});

describe('cluster scores', () => {
	const { X } = fx.kmeans;

	it('match silhouette_samples, calinski_harabasz_score and davies_bouldin_score', () => {
		for (const c of fx.clusterScores.cases) {
			closeAll(silhouetteSamples(X, c.labels), c.samples, 1e-10, 1e-12);
			expectClose(calinskiHarabasz(X, c.labels), c.calinskiHarabasz, 1e-10);
			expectClose(daviesBouldin(X, c.labels), c.daviesBouldin, 1e-10);
		}
	});

	it('silhouette parts: s from a and b, the nearest other cluster, 0 when alone', () => {
		const labels = fx.clusterScores.cases[1].labels;
		const parts = silhouetteParts(X, labels);
		parts.forEach((p, i) => {
			if (i === 44) return;
			expectClose(p.s, (p.b - p.a) / Math.max(p.a, p.b), 1e-12);
			expect(p.nearest).not.toBe(labels[i]);
		});
		expect(parts[44].s).toBe(0); // the only point with id 9
		expect(parts[3].s).toBeLessThan(0); // put into the wrong group
	});

	it('the parts of CH and DB rebuild the scores', () => {
		const labels = fx.clusterScores.cases[1].labels;
		const ch = calinskiHarabaszParts(X, labels);
		expectClose(
			ch.within + ch.between,
			withinSS(
				X,
				X.map(() => 0)
			),
			1e-12
		); // W + B = total
		expectClose((ch.between / (ch.k - 1) / ch.within) * (ch.n - ch.k), ch.score, 1e-12);
		const db = daviesBouldinParts(X, labels);
		expect(db.clusters).toHaveLength(4);
		db.clusters.forEach((c) => expect(c.worst).not.toBe(c.id));
		expectClose(db.clusters.reduce((t, c) => t + c.ratio, 0) / 4, db.score, 1e-12);
	});

	it('within-cluster sum of squares equals the inertia of the K-Means fit', () => {
		const fit = lloyd(X, fx.kmeans.init);
		expectClose(withinSS(X, fit.labels), fx.kmeans.inertia, 1e-12);
	});

	it('moving one cluster away leaves the inertia unchanged but raises silhouette and CH', () => {
		const labels = fx.kmeans.labels;
		const far = X.map((x, i) => (labels[i] === labels[0] ? [x[0] + 20, x[1] + 20] : x));
		expectClose(withinSS(far, labels), withinSS(X, labels), 1e-12);
		expect(silhouette(far, labels)).toBeGreaterThan(silhouette(X, labels));
		expect(calinskiHarabasz(far, labels)).toBeGreaterThan(calinskiHarabasz(X, labels));
		expect(daviesBouldin(far, labels)).toBeLessThan(daviesBouldin(X, labels));
	});
});

describe('DBSCAN', () => {
	const { X } = fx.dbscan;

	it('labels and core points match sklearn', () => {
		for (const c of fx.dbscan.cases) {
			const r = dbscan(X, c.eps, c.minSamples);
			expect(r.labels).toEqual(c.labels);
			const core = r.kinds.flatMap((k, i) => (k === 'core' ? [i] : []));
			expect(core).toEqual(c.core);
			r.kinds.forEach((k, i) => expect(k === 'noise').toBe(r.labels[i] === -1));
		}
	});

	it('every point is labelled exactly once by the events', () => {
		const ev = dbscanEvents(X, 0.3, 4);
		expect(ev.map((e) => e.index).sort((a, b) => a - b)).toEqual(X.map((_, i) => i));
	});

	it('k-distances match NearestNeighbors', () => {
		for (const [k, want] of Object.entries(fx.dbscan.kDistance))
			closeAll(kDistances(X, Number(k)), want, 1e-12);
	});
});

describe('hierarchical clustering', () => {
	const { X } = fx.hierarchical;
	const n = X.length;

	for (const [method, want] of Object.entries(fx.hierarchical.methods)) {
		it(`${method} linkage matches scipy`, () => {
			const merges = linkage(X, method as Linkage);
			merges.forEach((m, i) => {
				const [a, b, d, size] = want.Z[i];
				expect([m.a, m.b, m.size]).toEqual([a, b, size]);
				expectClose(m.distance, d, 1e-12);
			});
			expect(dendrogramLayout(merges, n).leaves).toEqual(want.leaves);
			for (const [k, labels] of Object.entries(want.maxclust))
				expect(cutTree(merges, n, Number(k))).toEqual(canonical(labels));
		});
	}

	it('a partial merge list lays out as a forest ordered by first point', () => {
		const merges = linkage(X, 'average').slice(0, 5);
		const { leaves, nodes } = dendrogramLayout(merges, n);
		expect([...leaves].sort((a, b) => a - b)).toEqual(X.map((_, i) => i));
		merges.forEach((m, i) => expect(nodes[n + i].height).toBe(m.distance));
		expect(leaves[0]).toBe(0);
	});

	it('cutting at a height keeps the merges at or below it', () => {
		const merges = linkage(X, 'average');
		const h = (merges[9].distance + merges[10].distance) / 2;
		expect(cutAtHeight(merges, n, h)).toEqual(cutTree(merges, n, n - 10));
		expect(new Set(cutAtHeight(merges, n, 0)).size).toBe(n);
	});

	it('ward distance is the increase in within-cluster sum of squares', () => {
		const sse = (idx: number[]) => {
			const c = [0, 1].map((j) => idx.reduce((s, i) => s + X[i][j], 0) / idx.length);
			return idx.reduce((s, i) => s + (X[i][0] - c[0]) ** 2 + (X[i][1] - c[1]) ** 2, 0);
		};
		const A = [0, 3, 5];
		const B = [1, 7];
		const d = clusterDistance(X, A, B, 'ward');
		expectClose(d ** 2 / 2, sse([...A, ...B]) - sse(A) - sse(B), 1e-12);
	});

	it('on the three settlements, only average and Ward find them at k = 3 (as scipy)', () => {
		const H = settlementHouses.map((p) => [p.x, p.y]);
		// Adjusted Rand index at k = 3, 4, 5 and the last merge height, from scipy's linkage/fcluster
		const want: Record<Linkage, { ari: number[]; top: number }> = {
			single: { ari: [0.631, 0.603, 0.93], top: 3.291 },
			complete: { ari: [0.683, 0.853, 0.802], top: 11.734 },
			average: { ari: [1, 0.865, 0.814], top: 5.695 },
			ward: { ari: [1, 0.865, 0.802], top: 19.658 }
		};
		for (const [method, w] of Object.entries(want)) {
			const merges = linkage(H, method as Linkage);
			expectClose(merges.at(-1)!.distance, w.top, 1e-3);
			[3, 4, 5].forEach((k, i) =>
				expectClose(adjustedRandIndex(settlementOf, cutTree(merges, H.length, k)), w.ari[i], 1e-3)
			);
		}
	});
});

describe('Gaussian mixture', () => {
	const { X, init } = fx.gmm;
	const start: Mixture = init.weights.map((w, k) => ({
		weight: w,
		mean: init.means[k],
		cov: init.covs[k]
	}));

	it('EM from a fixed start matches sklearn after 1, 3 and 25 iterations', () => {
		for (const run of fx.gmm.runs) {
			const mix = emPath(X, start, { maxIter: run.iterations, tol: -1 })[run.iterations];
			mix.forEach((g, k) => {
				expectClose(g.weight, run.weights[k], 1e-9);
				closeAll(g.mean, run.means[k], 1e-9);
				g.cov.forEach((row, a) => closeAll(row, run.covs[k][a], 1e-8));
			});
			expectClose(meanLogLikelihood(X, mix), run.score, 1e-10);
			responsibilities(X.slice(0, 5), mix).forEach((r, i) =>
				closeAll(r, run.proba[i], 1e-8, 1e-12)
			);
		}
	});

	it('the log-likelihood never falls along the EM path', () => {
		const ll = emPath(X, start, { maxIter: 40, tol: -1 }).map((m) => meanLogLikelihood(X, m));
		ll.slice(1).forEach((v, i) => expect(v).toBeGreaterThanOrEqual(ll[i] - 1e-12));
	});

	it('the fit from a k-means start is at least as good as the sklearn run', () => {
		const fit = fitGmm(X, 3);
		expect(-gmm.loss(fit, { X, k: 3 })).toBeGreaterThan(fx.gmm.runs[2].score - 1e-3);
	});

	it('on two long streets, K-Means cuts across them and random-data GMM restarts find them', () => {
		// sklearn on the same 50 stops: KMeans(2, n_init=200).inertia_ = 133.0998;
		// GaussianMixture(2, n_init=10) scores -3.667 with init 'kmeans', -2.796 with 'random_from_data'
		const S = streetStops.map((p) => [p.x, p.y]);
		const km = fitKMeans(S, 2, { seed: 0, nInit: 50 });
		expect(km.inertia).toBeCloseTo(133.0998, 3);
		expect(Math.abs(adjustedRandIndex(streetOf, km.labels))).toBeLessThan(0.05);
		expect(meanLogLikelihood(S, fitGmm(S, 2))).toBeCloseTo(-3.667, 3);
		const g = fitGmmRestarts(S, 2, { seed: 0, nInit: 10 });
		expect(g.logLikelihood).toBeCloseTo(-2.796, 3);
		expect(adjustedRandIndex(streetOf, predictComponent(S, g.mixture))).toBe(1);
	});

	it('next to a small tight village, K-Means moves the boundary into the big town', () => {
		// sklearn on the same 72 stops: KMeans(2, n_init=50).inertia_ = 153.53 (ARI 0.56); from the
		// true group means 153.82 (ARI 0.61); GaussianMixture(2, n_init=10) scores -3.125 with ARI 1
		const S = townVillageStops.map((p) => [p.x, p.y]);
		const km = fitKMeans(S, 2, { seed: 0, nInit: 50 });
		expect(km.inertia).toBeCloseTo(153.53, 2);
		expect(adjustedRandIndex(placeOf, km.labels)).toBeCloseTo(0.56, 2);
		const village = km.labels[60];
		expect(km.labels.slice(0, 60).filter((l) => l === village)).toHaveLength(8);
		expect(km.labels.slice(60).every((l) => l === village)).toBe(true);
		const g = fitGmmRestarts(S, 2, { seed: 0, nInit: 10 });
		expect(g.logLikelihood).toBeCloseTo(-3.125, 3);
		expect(adjustedRandIndex(placeOf, predictComponent(S, g.mixture))).toBe(1);
	});

	it('EM matches sklearn for every covariance type, BIC included', () => {
		for (const covType of COV_TYPES)
			for (const run of fx.gmmTypes[covType]) {
				const mix = emPath(X, start, { maxIter: run.iterations, tol: -1, covType })[run.iterations];
				mix.forEach((g, k) => {
					expectClose(g.weight, run.weights[k], 1e-9);
					closeAll(g.mean, run.means[k], 1e-9);
					g.cov.forEach((row, a) => closeAll(row, run.covs[k][a], 1e-8, 1e-12));
				});
				expectClose(meanLogLikelihood(X, mix), run.score, 1e-10);
				expectClose(bic(X, mix, covType), run.bic, 1e-10);
			}
	});

	it('counts parameters like sklearn', () => {
		// 2-D, k = 4: means 8 + weights 3 + covariances
		expect(nParameters(4, 2, 'full')).toBe(23);
		expect(nParameters(4, 2, 'tied')).toBe(14);
		expect(nParameters(4, 2, 'diag')).toBe(19);
		expect(nParameters(4, 2, 'spherical')).toBe(15);
	});

	it('on the river survey, BIC picks four full-covariance clouds, the four species', () => {
		// sklearn: GaussianMixture(k, covariance_type=t, n_init=10, tol=1e-6, max_iter=500,
		// random_state=0).bic(X) for k = 1…5 (at k = 6 the two land in different local optima)
		const want: Record<string, number[]> = {
			spherical: [1887.3, 1648.8, 1555.3, 1507.3, 1487.2],
			diag: [1890.7, 1647.2, 1557.8, 1518.4, 1502.0],
			tied: [1797.9, 1760.3, 1679.4, 1416.2, 1410.8],
			full: [1797.9, 1519.2, 1376.0, 1358.0, 1375.4]
		};
		const R = riverSurvey.map((p) => [p.x, p.y]);
		for (const covType of COV_TYPES)
			want[covType].forEach((b, i) =>
				expect(fitGmmBest(R, i + 1, { covType }).bic).toBeCloseTo(b, 1)
			);
		const best = fitGmmBest(R, 4, { covType: 'full' });
		expect(adjustedRandIndex(riverSpeciesOf, predictComponent(R, best.mixture))).toBe(1);
	});

	it('ellipse axes and covariance convert both ways', () => {
		const cov = [
			[1.2, 0.9],
			[0.9, 1.0]
		];
		const e = covEllipse(cov);
		expect(e.rx).toBeGreaterThanOrEqual(e.ry);
		ellipseCov(e.rx, e.ry, e.angle).forEach((row, a) => closeAll(row, cov[a], 1e-12));
	});
});

describe('symmetric eigen-decomposition', () => {
	function check(A: number[][]) {
		const n = A.length;
		const { values, vectors } = symmetricEigen(A);
		const scale = Math.max(1, ...A.flat().map(Math.abs));
		for (let i = 1; i < n; i++) expect(values[i]).toBeLessThanOrEqual(values[i - 1]);
		vectors.forEach((v, a) => {
			A.forEach((row, i) => {
				const av = row.reduce((s, x, j) => s + x * v[j], 0);
				expect(Math.abs(av - values[a] * v[i])).toBeLessThan(1e-10 * scale);
			});
			vectors.forEach((w, b) => {
				const dot = v.reduce((s, x, j) => s + x * w[j], 0);
				expect(Math.abs(dot - +(a === b))).toBeLessThan(1e-10);
			});
		});
	}
	it('random symmetric matrices: A v = λ v, orthonormal vectors, values descending', () => {
		const rng = createRng(5);
		for (const n of [1, 2, 3, 7, 20]) {
			const B = Array.from({ length: n }, () => Array.from({ length: n }, () => rng.normal()));
			check(B.map((r, i) => r.map((_, j) => B[i][j] + B[j][i])));
		}
	});
	it('a covariance with repeated and zero eigenvalues (constant columns)', () => {
		const rng = createRng(6);
		const X = Array.from({ length: 30 }, () => {
			const z = rng.normal();
			return [z, z, 0, rng.normal(), 3, -z];
		});
		const mean = X[0].map((_, j) => X.reduce((s, r) => s + r[j], 0) / X.length);
		const C = mean.map((_, a) =>
			mean.map((_, b) => X.reduce((s, r) => s + (r[a] - mean[a]) * (r[b] - mean[b]), 0) / 29)
		);
		check(C);
		const { values } = symmetricEigen(C);
		expect(values.filter((v) => Math.abs(v) < 1e-12).length).toBe(4);
	});
});

describe('PCA', () => {
	for (const [i, c] of fx.pca.entries()) {
		it(`components, variances and reconstruction match sklearn (case ${i})`, () => {
			const m = fitPca(c.X);
			closeAll(m.mean, c.mean, 1e-12);
			closeAll(m.explainedVariance, c.explainedVariance, 1e-9, 1e-12);
			closeAll(m.explainedVarianceRatio, c.ratio, 1e-9, 1e-12);
			// Components of near-zero variance are ill-determined; compare the well-separated ones.
			const sure = c.ratio.filter((r) => r > 0.01).length;
			m.components.slice(0, sure).forEach((v, k) => closeAll(v, c.components[k], 1e-8));
			pcaTransform(m, c.X.slice(0, 5), sure).forEach((z, r) =>
				closeAll(z, c.scores[r].slice(0, sure), 1e-8, 1e-10)
			);
			for (const [k, want] of Object.entries(c.reconstructionMse))
				expectClose(reconstructionMse(m, c.X, Number(k)), want, 1e-7, 1e-14);
		});
	}

	it('the projected variance peaks along the first component', () => {
		const X = fx.pca[0].X;
		const m = fitPca(X);
		const best = Math.atan2(m.components[0][1], m.components[0][0]);
		expectClose(projectedVariance(X, best), m.explainedVariance[0], 1e-10);
		for (const d of [-0.3, 0.1, 1])
			expect(projectedVariance(X, best + d)).toBeLessThan(m.explainedVariance[0]);
	});
});

describe('PCA in 3-D', () => {
	// sklearn PCA(n_components=3) on ellipsoid3d(ELLIPSOID_SDS) and ellipsoid3d(FLAT_SDS)
	const cases: [string, number[][], number[][], number[], number[]][] = [
		[
			'ellipsoid',
			ellipsoid3d(ELLIPSOID_SDS),
			[
				[0.6276263606, 0.52633442, 0.5736351017],
				[0.7681552994, -0.5384794537, -0.3463774155],
				[-0.1265803601, -0.65803644, 0.7422704737]
			],
			[9.000736772, 2.249563976, 0.2502449582],
			[0.7826356246, 0.1956049768, 0.0217593986]
		],
		[
			'almost flat',
			ellipsoid3d(FLAT_SDS),
			[
				[0.6275250055, 0.5266003759, 0.5735018845],
				[0.7682214382, -0.5386142023, -0.3460210441],
				[-0.1266814482, -0.6577133001, 0.7425395784]
			],
			[9.0002113124, 2.2489439794, 0.0100614031],
			[0.799363895, 0.1997424901, 0.0008936148]
		]
	];
	for (const [name, X, comps, variance, ratio] of cases)
		it(`components and variances of the ${name} match sklearn`, () => {
			expect(X.length).toBe(60);
			const m = fitPca(X);
			m.components.forEach((v, k) => closeAll(v, comps[k], 1e-8, 1e-9));
			closeAll(m.explainedVariance, variance, 1e-8);
			closeAll(m.explainedVarianceRatio, ratio, 1e-7);
		});

	it('direction and perpendicular give an orthonormal pair for any angles', () => {
		for (const [az, el, a] of [
			[0, 0, 0],
			[1.2, 0.7, 2],
			[-2, -1.4, 0.3],
			[0.5, Math.PI / 2, 1]
		]) {
			const w1 = direction(az, el);
			const w2 = perpendicular(az, el, a);
			expectClose(Math.hypot(...w1), 1, 1e-12);
			expectClose(Math.hypot(...w2), 1, 1e-12);
			expect(Math.abs(w1.reduce((s, v, j) => s + v * w2[j], 0))).toBeLessThan(1e-12);
		}
		// angle 0 is level, and anglesOf undoes direction
		expect(perpendicular(1, 0.5, 0)[2]).toBe(0);
		const back = anglesOf(direction(2.5, -0.6));
		expectClose(back.azimuth, 2.5, 1e-12);
		expectClose(back.elevation, -0.6, 1e-12);
	});

	it("the variance along PC1 and PCA's plane are the largest; the three axes add up to the total", () => {
		const X = ellipsoid3d(ELLIPSOID_SDS);
		const m = fitPca(X);
		const [p1, p2, p3] = m.components;
		expectClose(varianceAlong(X, p1), m.explainedVariance[0], 1e-10);
		expectClose(planeVariance(X, p1, p2), m.explainedVariance[0] + m.explainedVariance[1], 1e-10);
		const total = m.explainedVariance.reduce((a, b) => a + b, 0);
		const { azimuth, elevation } = anglesOf(p1);
		for (const d of [0.05, 0.4, 1.3]) {
			const w1 = direction(azimuth + d, elevation - d / 2);
			expect(varianceAlong(X, w1)).toBeLessThan(m.explainedVariance[0]);
			for (const a of [0, 1, 2.5]) {
				const w2 = perpendicular(azimuth + d, elevation - d / 2, a);
				const keep = planeVariance(X, w1, w2);
				expect(keep).toBeLessThan(m.explainedVariance[0] + m.explainedVariance[1]);
				expectClose(keep + varianceAlong(X, cross(w1, w2)), total, 1e-10);
			}
		}
		expectClose(Math.abs(cross(p1, p2).reduce((s, v, j) => s + v * p3[j], 0)), 1, 1e-10);
	});
});

describe('PCA on features in different units', () => {
	// sklearn PCA on heightWeight with height in m, cm, mm, and after StandardScaler
	const H = heightWeight.map((p) => [p.x, p.y]);
	const cases: [string, number[][], number[], number][] = [
		['m', H.map(([h, w]) => [h / 100, w]), [0.00526415, 0.99998614], 0.99996387],
		['cm', H, [0.58102366, 0.81388667], 0.83970853],
		['mm', H.map(([h, w]) => [h * 10, w]), [0.99655783, 0.08290054], 0.99133118],
		['z', standardize(H).Z, [Math.SQRT1_2, Math.SQRT1_2], 0.82940972]
	];
	for (const [unit, X, pc1, ratio] of cases)
		it(`PC1 with height in ${unit} matches sklearn`, () => {
			const m = fitPca(X);
			closeAll(m.components[0], pc1, 1e-7, 1e-8);
			expectClose(m.explainedVarianceRatio[0], ratio, 1e-7);
		});
});

describe('DBSCAN on groups of different density', () => {
	// sklearn: DBSCAN(0.08, min_samples=5) → ARI 0.849, 48 noise; HDBSCAN(min_cluster_size=5) → ARI 0.976
	it('no single ε or minimum finds all three groups', () => {
		const D = densityFixes.map((p) => [p.x, p.y]);
		let best = 0;
		for (let m = 2; m <= 10; m++)
			for (let i = 0; i < 48; i++) {
				const r = dbscan(D, Number((0.03 + 0.01 * i).toFixed(2)), m);
				best = Math.max(best, adjustedRandIndex(densityGroups, r.labels));
			}
		expect(best).toBeCloseTo(0.8485, 3);
		const r = dbscan(D, 0.08, 5);
		expect(r.labels.filter((l) => l < 0).length).toBe(48);
	});
});

describe('matchLabels', () => {
	it('renumbers a clustering to agree with a reference', () => {
		expect(matchLabels([0, 0, 1, 1, 2, 2], [2, 2, 0, 0, 1, 1])).toEqual([0, 0, 1, 1, 2, 2]);
		// one more cluster than the reference: the extra one gets the free number
		expect(matchLabels([0, 0, 1, 1], [1, 1, 0, 2])).toEqual([0, 0, 1, 2]);
	});
	it('pairs greedily above 7 clusters', () => {
		const ref = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9];
		const shifted = ref.map((g) => (g + 3) % 10);
		expect(matchLabels(ref, shifted)).toEqual(ref);
	});
});

describe('external cluster scores', () => {
	// sklearn rand_score, adjusted_rand_score, normalized_mutual_info_score,
	// homogeneity_completeness_v_measure and contingency_matrix on the same labelings
	const cases: [string, number[], number[], number[], number[][]][] = [
		[
			'split',
			[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
			[0, 0, 5, 5, 1, 1, 1, 1, 2, 2, 2, 2],
			[0.9393939394, 0.8358208955, 0.9048504845, 1, 0.8262346571],
			[
				[2, 0, 0, 2],
				[0, 4, 0, 0],
				[0, 0, 4, 0]
			]
		],
		[
			'merge',
			[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
			[0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2],
			[0.7575757576, 0.5217391304, 0.7336804367, 0.5793801643, 1],
			[
				[4, 0],
				[4, 0],
				[0, 4]
			]
		],
		[
			'mixed',
			[0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3],
			[3, 3, 1, 1, 1, 0, 0, 0, 2, 2, 2, 1],
			[0.7272727273, 0.1378809869, 0.5104259823, 0.5104259823, 0.5104259823],
			[
				[0, 1, 0, 2],
				[1, 2, 0, 0],
				[2, 0, 2, 0],
				[0, 1, 1, 0]
			]
		],
		['one cluster', [0, 0, 1, 1, 2, 2], [7, 7, 7, 7, 7, 7], [0.2, 0, 0, 0, 1], [[2], [2], [2]]]
	];
	// sklearn adjusted_mutual_info_score on the same labelings
	const ami: Record<string, number> = {
		split: 0.865727420471331,
		merge: 0.6948327978871072,
		mixed: 0.2111366436231138,
		'one cluster': 0
	};
	for (const [name, a, b, [ri, ari, nmi, h, c], table] of cases)
		it(`matches sklearn: ${name}`, () => {
			expectClose(adjustedMutualInfo(a, b), ami[name], 1e-9, 1e-12);
			expectClose(randIndex(a, b), ri, 1e-9);
			expectClose(adjustedRandIndex(a, b), ari, 1e-9);
			expectClose(normalizedMutualInfo(a, b), nmi, 1e-9);
			const hc = homogeneityCompleteness(a, b);
			expectClose(hc.homogeneity, h, 1e-9);
			expectClose(hc.completeness, c, 1e-9);
			expect(contingency(a, b).table).toEqual(table);
		});

	it('AMI: 1 for the same grouping under other names, and for one cluster on both sides', () => {
		expect(adjustedMutualInfo([1, 1, 2, 2], [5, 5, 7, 7])).toBeCloseTo(1, 12);
		expect(adjustedMutualInfo([0, 0, 0], [1, 1, 1])).toBe(1);
	});
});

describe('gap statistic', () => {
	// Reference sets drawn in Python with the same mulberry32 generator; log W from sklearn KMeans
	// (n_init 50 on the data, 10 on each reference set)
	for (const [i, c] of fx.gapStatistic.entries())
		it(`matches the reference sets and sklearn's inertias (case ${i + 1})`, () => {
			const refs = uniformReferences(c.X, c.B, c.seed);
			refs.forEach((R, b) => closeAll(R.flat(), c.refs[b].flat(), 1e-12, 1e-12));
			const g = gapStatistic(c.X, { kMax: c.kMax, B: c.B, seed: c.seed });
			// exact up to k = 3; above, both sides' restarts reach slightly different optima
			closeAll(g.logW.slice(0, 3), c.logW.slice(0, 3), 1e-9, 1e-9);
			closeAll(g.logW.slice(3), c.logW.slice(3), 0, 0.01);
			// On uniform reference data 10 restarts land in slightly different local optima than
			// sklearn's (log W off by up to 0.03 per fit); the gaps then differ by less than 0.015
			g.refLogW.forEach((r, b) => closeAll(r, c.refLogW[b], 0, 0.03));
			closeAll(g.gap, c.gap, 0, 0.015);
			closeAll(g.s, c.s, 0, 0.015);
			expect(g.chosen).toBe(c.chosen);
		});
});

describe('scoring with noise points', () => {
	const X = [[0], [1], [2], [10], [11], [12], [50], [80]];
	const labels = [0, 0, 0, 1, 1, 1, -1, -1];

	it('drop leaves the noise points out, cluster keeps −1, single gives each its own id', () => {
		const d = withNoise(X, labels, 'drop');
		expect(d.noise).toBe(2);
		expect(d.X).toEqual(X.slice(0, 6));
		expect(d.labels).toEqual(labels.slice(0, 6));
		expect(withNoise(X, labels, 'cluster').labels).toEqual(labels);
		expect(withNoise(X, labels, 'single').labels).toEqual([0, 0, 0, 1, 1, 1, 2, 3]);
	});

	it('leaving the noise out raises the silhouette, keeping it as a cluster lowers it', () => {
		const sil = (m: 'drop' | 'cluster' | 'single') => {
			const w = withNoise(X, labels, m);
			return silhouette(w.X, w.labels);
		};
		// sklearn silhouette_score on the same points and labels
		expectClose(sil('drop'), 0.8656565656565657, 1e-12);
		expectClose(sil('cluster'), 0.7487407520016216, 1e-12);
		expectClose(sil('single'), 0.6492424242424243, 1e-12);
	});
});
