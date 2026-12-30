import { describe, expect, it } from 'vitest';
import { dbscan } from '#lib/ml/dbscan.ts';
import { fitGmm } from '#lib/ml/gmm.ts';
import { cutTree, linkage } from '#lib/ml/hierarchical.ts';
import { elbowCurve, fitKMeans } from '#lib/ml/kmeans.ts';
import { fitPca } from '#lib/ml/pca.ts';
import {
	BODY_BOUNDS,
	bodySizes,
	CLOUD_BOUNDS,
	correlatedCloud,
	FISH_BOUNDS,
	fishCatch,
	PATH_BOUNDS,
	pathFixes,
	STOP_BOUNDS,
	VILLAGE_BOUNDS,
	deliveryStops,
	villages,
	type Point2
} from './clusters.ts';

const M = (pts: Point2[]) => pts.map((p) => [p.x, p.y]);
const inside = (pts: Point2[], [[x0, x1], [y0, y1]]: [[number, number], [number, number]]) =>
	pts.every((p) => p.x > x0 && p.x < x1 && p.y > y0 && p.y < y1);

describe('unsupervised datasets', () => {
	it('every dataset lies inside its plot bounds', () => {
		expect(inside(deliveryStops, STOP_BOUNDS)).toBe(true);
		expect(inside(pathFixes, PATH_BOUNDS)).toBe(true);
		expect(inside(villages, VILLAGE_BOUNDS)).toBe(true);
		expect(inside(fishCatch, FISH_BOUNDS)).toBe(true);
		expect(inside(bodySizes, BODY_BOUNDS)).toBe(true);
	});

	it('delivery stops have a clear elbow at k = 3', () => {
		const e = elbowCurve(M(deliveryStops), 5);
		expect(e[1] - e[2]).toBeGreaterThan(5 * (e[2] - e[3]));
	});

	it('DBSCAN finds both paths whole and leaves every stray as noise; k-means cuts the paths', () => {
		const X = M(pathFixes);
		for (const eps of [0.2, 0.25, 0.3]) {
			const { labels } = dbscan(X, eps, 4);
			expect(
				labels
					.slice(0, 100)
					.filter((_, i) => i % 2 === 0)
					.every((l) => l === 0)
			).toBe(true);
			expect(
				labels
					.slice(0, 100)
					.filter((_, i) => i % 2 === 1)
					.every((l) => l === 1)
			).toBe(true);
			expect(labels.slice(100).every((l) => l === -1)).toBe(true);
		}
		const km = fitKMeans(X, 2).labels.slice(0, 100);
		expect(new Set(km.filter((_, i) => i % 2 === 0)).size).toBe(2);
	});

	it('villages form three valleys and one village on its own', () => {
		const labels = cutTree(linkage(M(villages), 'single'), villages.length, 4);
		expect(labels).toEqual([0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3]);
	});

	it('the fish mixture has three distinct components', () => {
		const means = fitGmm(M(fishCatch), 3)
			.map((g) => g.mean)
			.sort((a, b) => a[0] - b[0]);
		[22, 30, 37].forEach((x, k) => expect(Math.abs(means[k][0] - x)).toBeLessThan(1.5));
	});

	it('body sizes are dominated by one direction', () => {
		expect(fitPca(M(bodySizes)).explainedVarianceRatio[0]).toBeGreaterThan(0.9);
	});

	it('the adjustable cloud has the chosen correlation and spreads, and fits its bounds', () => {
		for (const [rho, sd2] of [
			[0, 1],
			[0.8, 1],
			[-0.6, 0.5],
			[0.95, 0.1],
			[1, 1],
			[-1, 0.5]
		]) {
			const X = M(correlatedCloud(rho, sd2));
			const n = X.length;
			const m = [0, 1].map((j) => X.reduce((a, r) => a + r[j], 0) / n);
			const cov = (i: number, j: number) =>
				X.reduce((a, r) => a + (r[i] - m[i]) * (r[j] - m[j]), 0) / (n - 1);
			expect(Math.sqrt(cov(0, 0))).toBeCloseTo(1, 2);
			expect(Math.sqrt(cov(1, 1))).toBeCloseTo(sd2, 2);
			if (sd2 >= 0.5) expect(cov(0, 1) / Math.sqrt(cov(0, 0) * cov(1, 1))).toBeCloseTo(rho, 2);
			expect(inside(correlatedCloud(rho, sd2), CLOUD_BOUNDS)).toBe(true);
		}
	});
});
