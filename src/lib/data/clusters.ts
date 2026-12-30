import { createRng } from '#lib/ml/rng.ts';
import { blobs, moons } from './synthetic.ts';

/** Datasets for the clustering and dimensionality-reduction chapters. No labels are shown to you; they only exist to build the data. */

const round = (v: number, digits = 2) => Number(v.toFixed(digits));

export interface Point2 {
	x: number;
	y: number;
}

/**
 * K-Means: delivery stops in a town (km east, km north). Three neighbourhoods of different
 * size; you place the depots (centroids).
 */
export const deliveryStops: Point2[] = blobs(51, {
	centers: [
		[2.5, 7],
		[7, 7.5],
		[5, 2.5]
	],
	n: 18,
	sd: [0.9, 1.1, 1.0]
}).map((p) => ({ x: p.x1, y: p.x2 }));

export const STOP_BOUNDS: [[number, number], [number, number]] = [
	[0, 10],
	[0, 10]
];

/**
 * K-Means, second example: 50 stops along two long parallel streets (km east, km north), 25
 * per street, slightly tilted. The streets are 2.4 km apart but 8 km long, so the lowest
 * inertia for k = 2 cuts both streets in half (west / east) instead of separating them.
 */
export const streetStops: Point2[] = (() => {
	const rng = createRng(71);
	const out: Point2[] = [];
	for (const base of [3.2, 5.6])
		for (let i = 0; i < 25; i++) {
			const x = 1 + 8 * rng.next();
			out.push({ x: round(x), y: round(base + 0.2 * (x - 5) + rng.normal(0, 0.3)) });
		}
	return out;
})();

/** The street of each of `streetStops`: 0 = southern street, 1 = northern street. */
export const streetOf: number[] = streetStops.map((_, i) => (i < 25 ? 0 : 1));

/**
 * K-Means, third example: a big, spread-out town (60 stops, sd 1.2 km) next to a small, tight
 * village (12 stops, sd 0.3 km), 3.6 km apart (km east, km north). K-Means puts the boundary
 * midway between the two depots, so the village depot takes the town's eastern edge.
 */
export const townVillageStops: Point2[] = [
	...blobs(11, { centers: [[3.8, 5]], n: 60, sd: 1.2 }),
	...blobs(511, { centers: [[7.4, 5.3]], n: 12, sd: 0.3 })
].map((p) => ({ x: p.x1, y: p.x2 }));

/** The place of each of `townVillageStops`: 0 = town, 1 = village. */
export const placeOf: number[] = townVillageStops.map((_, i) => (i < 60 ? 0 : 1));

/**
 * DBSCAN: GPS fixes of walkers on two curved paths in a park (km), plus stray fixes scattered
 * over the park. K-Means cuts the curves apart; density-based clustering follows them.
 */
export const pathFixes: Point2[] = (() => {
	const rng = createRng(61);
	const curves = moons(63, { n: 50, noise: 0.04 }).map((p) => ({ x: p.x1, y: p.x2 }));
	const strays: Point2[] = [];
	while (strays.length < 12) {
		const s = { x: round(-1.3 + rng.next() * 3.6), y: round(-0.9 + rng.next() * 2.3) };
		// Strays lie off the paths: at least 0.3 km from every fix on a path.
		if (curves.every((c) => Math.hypot(c.x - s.x, c.y - s.y) >= 0.3)) strays.push(s);
	}
	return [...curves, ...strays];
})();

/** The true grouping of `pathFixes`: 0 = upper path, 1 = lower path, 2 = stray fix. */
export const pathFixGroups: number[] = pathFixes.map((_, i) => (i < 100 ? i % 2 : 2));

export const PATH_BOUNDS: [[number, number], [number, number]] = [
	[-1.5, 2.5],
	[-1, 1.5]
];

/**
 * DBSCAN, second example: GPS fixes in a park with groups of different density (km). A crowded
 * playground and a café terrace right next to it (25 fixes each, sd 50 m, centres 320 m apart),
 * a wide meadow (40 fixes, sd 350 m) and 8 stray fixes. No single ε separates the two crowded
 * groups and still holds the meadow together.
 */
export const densityFixes: Point2[] = (() => {
	const crowded = blobs(83, {
		centers: [
			[0.9, 1.6],
			[1.22, 1.6]
		],
		n: 25,
		sd: 0.05
	});
	const meadow = blobs(133, { centers: [[2.8, 0.9]], n: 40, sd: 0.35 });
	const pts = [...crowded, ...meadow].map((p) => ({ x: p.x1, y: p.x2 }));
	const rng = createRng(84);
	let strays = 0;
	while (strays < 8) {
		const s = { x: round(0.1 + rng.next() * 3.8), y: round(0.1 + rng.next() * 2.3) };
		// Strays lie at least 350 m from every other fix.
		if (pts.every((c) => Math.hypot(c.x - s.x, c.y - s.y) >= 0.35)) {
			pts.push(s);
			strays++;
		}
	}
	return pts;
})();

/** The true group of `densityFixes`: 0 = playground, 1 = café terrace, 2 = meadow, 3 = stray fix. */
export const densityGroups: number[] = densityFixes.map((_, i) =>
	i < 50 ? (i < 25 ? 0 : 1) : i < 90 ? 2 : 3
);

export const DENSITY_BOUNDS: [[number, number], [number, number]] = [
	[0, 4],
	[0, 2.5]
];

/**
 * Hierarchical clustering: twelve villages on a map (km), named A–L. Two valleys with a few
 * villages each and one village on its own; small enough to merge by hand.
 */
export const villages: (Point2 & { name: string })[] = [
	[1.2, 7.8],
	[2.0, 8.6],
	[1.6, 6.9],
	[3.1, 7.4],
	[6.8, 8.2],
	[7.9, 8.9],
	[7.4, 7.1],
	[5.0, 2.4],
	[6.1, 1.6],
	[5.6, 3.3],
	[7.2, 2.9],
	[1.8, 2.0]
].map(([x, y], i) => ({ x, y, name: String.fromCharCode(65 + i) }));

export const VILLAGE_BOUNDS: [[number, number], [number, number]] = [
	[0, 10],
	[0, 10]
];

/**
 * Hierarchical clustering, second example: 40 houses on a map (km) in three settlements. A long
 * village of 14 houses strung along a river (an arc 8.4 km wide, about 0.65 km between houses),
 * a round town of 16 houses, a small hamlet of 8, and two lone farms, one belonging to the town
 * and one to the hamlet. Too many to merge by hand; the four linkages disagree on it.
 */
export const settlementHouses: Point2[] = (() => {
	const rng = createRng(18);
	const out: Point2[] = [];
	for (let i = 0; i < 14; i++) {
		const t = i / 13;
		out.push({
			x: round(0.8 + 8.4 * t + rng.normal(0, 0.1)),
			y: round(8 - Math.sin(t * Math.PI) + rng.normal(0, 0.1))
		});
	}
	for (let i = 0; i < 16; i++)
		out.push({ x: round(rng.normal(2.8, 0.55)), y: round(rng.normal(3, 0.55)) });
	for (let i = 0; i < 8; i++)
		out.push({ x: round(rng.normal(7.2, 0.4)), y: round(rng.normal(3.2, 0.4)) });
	out.push({ x: 0.4, y: 0.3 }, { x: 9.6, y: 0.4 });
	return out;
})();

/** The settlement of each of `settlementHouses`: 0 = river village, 1 = town, 2 = hamlet. */
export const settlementOf: number[] = settlementHouses.map((_, i) =>
	i < 14 ? 0 : i < 30 || i === 38 ? 1 : 2
);

export const SETTLEMENT_BOUNDS: [[number, number], [number, number]] = [
	[0, 10],
	[0, 9]
];

/**
 * Gaussian mixture: length (cm) and weight (dag, 10 g) of fish of three species caught in a lake.
 * Within a species, longer fish are heavier, so each cloud is a tilted ellipse; two of them
 * overlap.
 */
export const fishCatch: Point2[] = (() => {
	const rng = createRng(71);
	const species: { mean: [number, number]; sd: [number, number]; rho: number; n: number }[] = [
		{ mean: [22, 15], sd: [2.2, 2.6], rho: 0.85, n: 30 },
		{ mean: [30, 26], sd: [2.4, 3.2], rho: 0.8, n: 30 },
		{ mean: [37, 18], sd: [2.0, 2.0], rho: 0.5, n: 20 }
	];
	return species.flatMap(({ mean, sd, rho, n }) =>
		Array.from({ length: n }, () => {
			const a = rng.normal();
			const b = rng.normal();
			return {
				x: round(mean[0] + sd[0] * a, 1),
				y: round(mean[1] + sd[1] * (rho * a + Math.sqrt(1 - rho * rho) * b), 1)
			};
		})
	);
})();

export const FISH_BOUNDS: [[number, number], [number, number]] = [
	[14, 44],
	[5, 38]
];

/**
 * Gaussian mixture, second example: a river survey of 125 fish of four species, length (cm) and
 * weight (dag). Three species are slim, so weight rises steeply with length (tilted ellipses of
 * different size); the fourth is deep-bodied and short, a nearly round cloud. With full
 * covariances BIC picks k = 4 and finds the species; round or axis-aligned clouds need more
 * components to imitate the tilt, and one shared (tied) shape fits none of them.
 */
const RIVER_SPECIES: { mean: [number, number]; sd: [number, number]; rho: number; n: number }[] = [
	{ mean: [14, 5], sd: [1.5, 1.3], rho: 0.92, n: 35 },
	{ mean: [25, 18], sd: [2.5, 3], rho: 0.9, n: 35 },
	{ mean: [35, 33], sd: [2.5, 3.5], rho: 0.9, n: 30 },
	{ mean: [37, 14], sd: [1.8, 1.8], rho: 0.2, n: 25 }
];
export const riverSurvey: Point2[] = (() => {
	const rng = createRng(90);
	return RIVER_SPECIES.flatMap(({ mean, sd, rho, n }) =>
		Array.from({ length: n }, () => {
			const a = rng.normal();
			const b = rng.normal();
			return {
				x: round(mean[0] + sd[0] * a, 1),
				y: round(mean[1] + sd[1] * (rho * a + Math.sqrt(1 - rho * rho) * b), 1)
			};
		})
	);
})();
/** The species (0–3) of each fish in `riverSurvey`. */
export const riverSpeciesOf: number[] = RIVER_SPECIES.flatMap((s, i) => Array(s.n).fill(i));

export const RIVER_BOUNDS: [[number, number], [number, number]] = [
	[8, 44],
	[0, 44]
];

/**
 * PCA: height and arm span (cm) of 40 adults. The two are strongly correlated, so one direction
 * (overall size) carries most of the variance.
 */
export const bodySizes: Point2[] = (() => {
	const rng = createRng(81);
	return Array.from({ length: 40 }, () => {
		const size = rng.normal(0, 8);
		return {
			x: round(172 + size + rng.normal(0, 2.2), 1),
			y: round(173 + 1.05 * size + rng.normal(0, 2.6), 1)
		};
	});
})();

export const BODY_BOUNDS: [[number, number], [number, number]] = [
	[145, 200],
	[145, 200]
];

/**
 * 40 standard-normal pairs, whitened: sample mean 0, standard deviation 1 (n − 1) and correlation 0, exactly.
 * `correlatedCloud` reshapes these same points, so every setting shows the same 40 points.
 */
const WHITE: [number, number][] = (() => {
	const rng = createRng(29);
	const raw = Array.from({ length: 40 }, () => [rng.normal(), rng.normal()]);
	const n = raw.length;
	const m = [0, 1].map((j) => raw.reduce((a, r) => a + r[j], 0) / n);
	const c = raw.map((r) => [r[0] - m[0], r[1] - m[1]]);
	const cov = (i: number, j: number) => c.reduce((a, r) => a + r[i] * r[j], 0) / (n - 1);
	// Cholesky factor of the sample covariance, then solve L·z = c for each row.
	const l11 = Math.sqrt(cov(0, 0));
	const l21 = cov(0, 1) / l11;
	const l22 = Math.sqrt(cov(1, 1) - l21 ** 2);
	return c.map(([a, b]) => {
		const z1 = a / l11;
		return [z1, (b - l21 * z1) / l22];
	});
})();

/** Largest distance of a whitened point from the origin: bounds that fit every setting of `correlatedCloud`. */
const WHITE_RADIUS = Math.max(...WHITE.map(([a, b]) => Math.hypot(a, b)));
export const CLOUD_BOUNDS: [[number, number], [number, number]] = [
	[-1.1 * WHITE_RADIUS, 1.1 * WHITE_RADIUS],
	[-1.1 * WHITE_RADIUS, 1.1 * WHITE_RADIUS]
];

/**
 * Two features in one unit with standard deviations 1 and `sd2` (at most 1) and correlation `rho`, before rounding
 * to two decimals.
 */
export function correlatedCloud(rho: number, sd2 = 1): Point2[] {
	const k = Math.sqrt(1 - rho ** 2);
	return WHITE.map(([a, b]) => ({ x: round(a), y: round(sd2 * (rho * a + k * b)) }));
}

/**
 * PCA, second example: height (whole cm) and weight (kg, one decimal) of 40 people. The same
 * data in m, cm or mm gives three different first components; standardised, PC1 sits at 45°.
 */
export const heightWeight: Point2[] = (() => {
	const rng = createRng(37);
	return Array.from({ length: 40 }, () => {
		const z = rng.normal(0, 1);
		return {
			x: round(172 + 9 * z, 0),
			y: round(73 + 12 * (0.65 * z + 0.76 * rng.normal(0, 1)), 1)
		};
	});
})();

/**
 * Judging clusters: five point layouts (km east, km north) with the groups they were built
 * from. Each shows where inertia, silhouette, Calinski–Harabasz and Davies–Bouldin agree or not.
 */
export type ScoreLayoutId = 'clear' | 'close' | 'outlier' | 'nested' | 'moons';
export interface ScoreLayout {
	points: Point2[];
	/** The group each point was drawn from: the starting point of your grouping. */
	groups: number[];
}

const layout = (pts: { x1: number; x2: number; label: number }[]): ScoreLayout => ({
	points: pts.map((p) => ({ x: p.x1, y: p.x2 })),
	groups: pts.map((p) => p.label)
});

export const scoreLayouts: Record<ScoreLayoutId, ScoreLayout> = {
	/** Three round, well separated groups: every score picks k = 3. */
	clear: layout(
		blobs(5, {
			centers: [
				[2.5, 7],
				[7.5, 7.5],
				[5, 2.5]
			],
			n: 12,
			sd: 0.7
		})
	),
	/** Two groups that touch: drag one away and only the inertia stays the same. */
	close: layout(
		blobs(7, {
			centers: [
				[4, 5],
				[6.2, 5]
			],
			n: 15,
			sd: 0.7
		})
	),
	/** Two groups and one far point that belongs to the eastern one. */
	outlier: layout([
		...blobs(9, {
			centers: [
				[3, 4],
				[7, 4]
			],
			n: 14,
			sd: 0.7
		}),
		{ x1: 9.5, x2: 9.5, label: 1 }
	]),
	/** Two pairs of groups: the silhouette prefers the pairs (k = 2), Calinski–Harabasz the four groups. */
	nested: layout(
		blobs(11, {
			centers: [
				[2, 2.5],
				[4.2, 2.5],
				[6, 7.5],
				[8.2, 7.5]
			],
			n: 10,
			sd: 0.5
		})
	),
	/** Two interleaving moons: every score prefers K-Means' straight cut to the moons. */
	moons: layout(
		moons(13, { n: 25, noise: 0.08 }).map((p) => ({
			...p,
			x1: round(1.6 + (p.x1 + 1) * 2.3),
			x2: round(3.2 + (p.x2 + 0.5) * 2.3)
		}))
	)
};

/** Judging clusters, gap statistic: one round cloud of 36 points without any groups. */
export const oneCloud: ScoreLayout = layout(
	blobs(2, {
		centers: [[5, 5]],
		n: 36,
		sd: 1.3
	})
);

/**
 * t-SNE, "what the map hides": small inputs (arbitrary units), with the group of every point.
 * `sizes`: a tight group (sd 1) and a spread-out one (sd 10). `distances`: two groups 8 apart and
 * a third 40 from the first, 40 points each; `distances200` the same with 200 each. `noise`: one
 * Gaussian cloud in 2-D, `noise100` one in 100-D (120 points each). `nested`: two groups of 75
 * around the same centre in 50-D, the inner one 50 times tighter (sd 10 and 0.2).
 */
export interface ShapeSet {
	X: number[][];
	group: number[];
}
function shapeBlobs(seed: number, specs: [number[], number, number][]): ShapeSet {
	const rng = createRng(seed);
	const X: number[][] = [];
	const group: number[] = [];
	specs.forEach(([centre, sd, n], g) => {
		for (let i = 0; i < n; i++) {
			X.push(centre.map((c) => round(rng.normal(c, sd))));
			group.push(g);
		}
	});
	return { X, group };
}
const threeGroups = (n: number): [number[], number, number][] => [
	[[0, 0], 1, n],
	[[8, 0], 1, n],
	[[40, 0], 1, n]
];
export type ShapeId = 'sizes' | 'distances' | 'distances200' | 'noise' | 'noise100' | 'nested';
export const tsneShapes: Record<ShapeId, ShapeSet> = {
	sizes: shapeBlobs(3, [
		[[0, 0], 1, 60],
		[[40, 0], 10, 60]
	]),
	distances: shapeBlobs(4, threeGroups(40)),
	distances200: shapeBlobs(4, threeGroups(200)),
	noise: shapeBlobs(6, [[[0, 0], 1, 120]]),
	noise100: shapeBlobs(6, [[Array(100).fill(0), 1, 120]]),
	nested: shapeBlobs(9, [
		[Array(50).fill(0), 10, 75],
		[Array(50).fill(0), 0.2, 75]
	])
};

/**
 * The high-dimensional shapes as CSV (group, then the coordinates; no header), served under
 * `static/data/` for the Python snippets. `scripts/gen_tsne_shapes.ts` writes the files.
 */
export const SHAPE_CSV = { noise100: 'tsne-noise100.csv', nested: 'tsne-nested.csv' } as const;
export const shapeCsv = (s: ShapeSet) =>
	s.X.map((row, i) => [s.group[i], ...row].join(',')).join('\n') + '\n';

/**
 * Judging clusters, external scores: 36 points (km) from three known groups of 12, the first two
 * touching, so K-Means with k = 3 puts a few points into the wrong group.
 */
export const knownGroups: ScoreLayout = layout(
	blobs(1, {
		centers: [
			[2.8, 6.8],
			[4.6, 6.2],
			[6.5, 2.8]
		],
		n: 12,
		sd: 0.75
	})
);

/**
 * t-SNE, fourth example: a Swiss roll, a flat sheet rolled up in 3-D (like sklearn's
 * `make_swiss_roll`, without noise). 300 points; `X` = [x, height, z]; `sheet` = where each point
 * lies on the unrolled sheet (arc length along the spiral, height), used to judge the maps.
 */
export const swissRoll: { X: [number, number, number][]; sheet: [number, number][]; t: number[] } =
	(() => {
		const rng = createRng(8);
		const arc = (t: number) => 0.5 * (t * Math.sqrt(1 + t * t) + Math.asinh(t));
		const X: [number, number, number][] = [];
		const sheet: [number, number][] = [];
		const ts: number[] = [];
		for (let i = 0; i < 300; i++) {
			const t = round(1.5 * Math.PI * (1 + 2 * rng.next()), 3);
			const h = round(15 * rng.next());
			X.push([round(t * Math.cos(t)), h, round(t * Math.sin(t))]);
			sheet.push([arc(t), h]);
			ts.push(t);
		}
		return { X, sheet, t: ts };
	})();

/**
 * t-SNE, sixth example: a trefoil knot in 3-D, 200 points evenly spaced in t ∈ [0, 2π)
 * (x = sin t + 2 sin 2t, y = cos t − 2 cos 2t, z = −sin 3t). Neighbouring indices are neighbours
 * on the knot, and the last point is next to the first.
 */
export const trefoil: { X: [number, number, number][]; t: number[] } = (() => {
	const X: [number, number, number][] = [];
	const t: number[] = [];
	for (let i = 0; i < 200; i++) {
		const a = (2 * Math.PI * i) / 200;
		X.push([
			round(Math.sin(a) + 2 * Math.sin(2 * a)),
			round(Math.cos(a) - 2 * Math.cos(2 * a)),
			round(-Math.sin(3 * a))
		]);
		t.push(round(a, 3));
	}
	return { X, t };
})();

/**
 * 60 standard-normal triples, whitened: sample mean 0 and sample covariance (n − 1) the identity, exactly.
 * `ellipsoid3d` stretches and turns these same points, so both 3-D PCA clouds show the same 60 points.
 */
const WHITE3: number[][] = (() => {
	const rng = createRng(63);
	const n = 60;
	const raw = Array.from({ length: n }, () => [rng.normal(), rng.normal(), rng.normal()]);
	const m = [0, 1, 2].map((j) => raw.reduce((a, r) => a + r[j], 0) / n);
	const c = raw.map((r) => r.map((v, j) => v - m[j]));
	const S = [0, 1, 2].map((i) =>
		[0, 1, 2].map((j) => c.reduce((a, r) => a + r[i] * r[j], 0) / (n - 1))
	);
	// Cholesky factor L of S, then solve L·z = c for each row (forward substitution).
	const L = [0, 1, 2].map(() => [0, 0, 0]);
	for (let i = 0; i < 3; i++)
		for (let j = 0; j <= i; j++) {
			let s = S[i][j];
			for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
			L[i][j] = i === j ? Math.sqrt(s) : s / L[j][j];
		}
	return c.map((r) => {
		const z = [0, 0, 0];
		for (let i = 0; i < 3; i++) {
			let s = r[i];
			for (let k = 0; k < i; k++) s -= L[i][k] * z[k];
			z[i] = s / L[i][i];
		}
		return z;
	});
})();

/**
 * A fixed rotation (turn 40° about x₃, tilt 35° about x₂, roll 25° about x₁), so that none of the ellipsoid's axes
 * lines up with x₁, x₂ or x₃. Its columns are the true axes, longest first.
 */
export const ELLIPSOID_AXES: number[][] = (() => {
	const r = (d: number) => (d * Math.PI) / 180;
	const [a, b, g] = [r(40), r(35), r(25)];
	const Rz = [
		[Math.cos(a), -Math.sin(a), 0],
		[Math.sin(a), Math.cos(a), 0],
		[0, 0, 1]
	];
	const Ry = [
		[Math.cos(b), 0, -Math.sin(b)],
		[0, 1, 0],
		[Math.sin(b), 0, Math.cos(b)]
	];
	const Rx = [
		[1, 0, 0],
		[0, Math.cos(g), -Math.sin(g)],
		[0, Math.sin(g), Math.cos(g)]
	];
	const mul = (A: number[][], B: number[][]) =>
		A.map((row) => [0, 1, 2].map((j) => row.reduce((s, v, k) => s + v * B[k][j], 0)));
	return mul(mul(Rz, Ry), Rx);
})();

/**
 * PCA in 3-D: 60 points in an ellipsoid with standard deviations `sds` along its three axes (before rounding to two
 * decimals), turned by `ELLIPSOID_AXES`. The default (3, 1.5, 0.5) keeps about 78 / 20 / 2 % of the variance on its
 * axes; (3, 1.5, 0.1) is almost flat.
 */
export function ellipsoid3d(sds: [number, number, number] = [3, 1.5, 0.5]): number[][] {
	return WHITE3.map((z) =>
		[0, 1, 2].map((i) => round(ELLIPSOID_AXES[i].reduce((s, v, k) => s + v * sds[k] * z[k], 0)))
	);
}
export const ELLIPSOID_SDS: [number, number, number] = [3, 1.5, 0.5];
export const FLAT_SDS: [number, number, number] = [3, 1.5, 0.1];

/**
 * Hierarchical clustering, top-down section, second example: two round towns of 16 houses,
 * 5.6 km apart, joined by a road with 8 houses 0.4 km apart (km). Each road house belongs to the
 * nearer town. The road houses are so close together that bottom-up linkages make the road one
 * group before it meets either town.
 */
export const roadHouses: Point2[] = (() => {
	const rng = createRng(5);
	const out: Point2[] = [];
	for (let i = 0; i < 16; i++)
		out.push({ x: round(rng.normal(2.2, 0.6)), y: round(rng.normal(4.5, 0.6)) });
	for (let i = 0; i < 16; i++)
		out.push({ x: round(rng.normal(7.8, 0.6)), y: round(rng.normal(4.5, 0.6)) });
	for (let i = 0; i < 8; i++)
		out.push({
			x: round(3.4 + 3.2 * ((i + 0.5) / 8) + rng.normal(0, 0.05)),
			y: round(4.5 + rng.normal(0, 0.08))
		});
	return out;
})();

/** The town of each of `roadHouses`: 0 = west, 1 = east; road houses count to the nearer town. */
export const roadTownOf: number[] = roadHouses.map((h, i) =>
	i < 16 ? 0 : i < 32 ? 1 : h.x < 5 ? 0 : 1
);

export const ROAD_BOUNDS: [[number, number], [number, number]] = [
	[0, 10],
	[1.5, 7.5]
];

/**
 * BIRCH: 2,000 lightning strikes (km east, km north) from three storm cells, in the order they
 * were recorded. Each strike comes from cell 0 (west, 45 %, sd 0.9), cell 1 (north-east, 25 %,
 * sd 0.6) or cell 2 (south, 30 %, sd 1.0) at random, so the cells take turns in the stream.
 * The first 40 strikes are the ones you sort by hand.
 */
export const STORM_CELLS: { centre: [number, number]; sd: number; share: number }[] = [
	{ centre: [2.8, 6.6], sd: 0.9, share: 0.45 },
	{ centre: [7.2, 7.6], sd: 0.6, share: 0.25 },
	{ centre: [6.0, 2.6], sd: 1.0, share: 0.3 }
];
function strikes(n: number, seed: number) {
	const rng = createRng(seed);
	const X: Point2[] = [];
	const cell: number[] = [];
	for (let i = 0; i < n; i++) {
		const u = rng.next();
		const c =
			u < STORM_CELLS[0].share ? 0 : u < STORM_CELLS[0].share + STORM_CELLS[1].share ? 1 : 2;
		const { centre, sd } = STORM_CELLS[c];
		X.push({ x: round(rng.normal(centre[0], sd)), y: round(rng.normal(centre[1], sd)) });
		cell.push(c);
	}
	return { X, cell };
}
const strikeStream = strikes(2000, 23);
export const lightningStrikes: Point2[] = strikeStream.X;
/** The storm cell of each of `lightningStrikes`. */
export const strikeCellOf: number[] = strikeStream.cell;
/** The first 40 strikes: the stream you sort by hand. */
export const FIRST_STRIKES = 40;

export const STRIKE_BOUNDS: [[number, number], [number, number]] = [
	[-0.5, 10],
	[-0.5, 10]
];

/** The strikes as CSV (cell, km east, km north; no header) for the Python snippets, under `static/data/`. */
export const STRIKES_CSV = 'birch-strikes.csv';
export const strikesCsv = () =>
	lightningStrikes.map((p, i) => `${strikeCellOf[i]},${p.x},${p.y}`).join('\n') + '\n';
