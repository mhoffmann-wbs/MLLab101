import { describe, expect, it } from 'vitest';
import { BLEND_BOUNDS, blendOutlier, blends } from './blends.ts';
import { fitSvm, functionalMargins, marginWidth, svmLinear } from '#lib/ml/svm.ts';
import { pointsToXY } from '#lib/ml/metrics.ts';

describe('blends', () => {
	it('has 20 per class inside the plot range', () => {
		expect(blends).toHaveLength(40);
		for (const p of [...blends, blendOutlier]) {
			expect(p.x1).toBeGreaterThanOrEqual(BLEND_BOUNDS[0][0]);
			expect(p.x1).toBeLessThanOrEqual(BLEND_BOUNDS[0][1]);
			expect(p.x2).toBeGreaterThanOrEqual(BLEND_BOUNDS[1][0]);
			expect(p.x2).toBeLessThanOrEqual(BLEND_BOUNDS[1][1]);
		}
	});

	it('is separable with a clear gap, but not with the outlier', () => {
		const { X, y } = pointsToXY(blends);
		const hard = svmLinear(fitSvm(X, y, { C: 1000 }));
		expect(Math.min(...functionalMargins(hard, X, y))).toBeGreaterThan(0.99);
		expect(marginWidth(hard)).toBeGreaterThan(3);
		const all = pointsToXY([...blends, blendOutlier]);
		const soft = svmLinear(fitSvm(all.X, all.y, { C: 1000 }));
		expect(Math.min(...functionalMargins(soft, all.X, all.y))).toBeLessThan(0);
	});
});
