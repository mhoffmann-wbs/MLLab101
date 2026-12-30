import { describe, expect, it } from 'vitest';
import { frame3d, project3d, viewAlong } from './project3d.ts';

describe('project3d', () => {
	const c = [0, 0, 0];
	it('shows the up axis vertically from the side and drops it from above', () => {
		const side = project3d([0, 0, 2], c, { yaw: 0, pitch: 0, up: 2 });
		expect(side.x).toBeCloseTo(0);
		expect(side.y).toBeCloseTo(2);
		const top = project3d([3, 4, 2], c, { yaw: 0, pitch: Math.PI / 2, up: 2 });
		expect([top.x, top.y]).toEqual([expect.closeTo(3), expect.closeTo(4)]);
	});

	it('turns around the up axis without changing lengths', () => {
		const p = project3d([1, 0, 0], c, { yaw: Math.PI / 2, pitch: 0, up: 2 });
		expect(p.x).toBeCloseTo(0);
		expect(p.depth).toBeCloseTo(1);
		const q = project3d([1, 2, 3], c, { yaw: 0.7, pitch: 0.4, up: 1 });
		expect(Math.hypot(q.x, q.y, q.depth)).toBeCloseTo(Math.hypot(1, 2, 3));
	});

	it('frames the points by the middle of their box and the farthest point', () => {
		const f = frame3d([
			[0, 0, 0],
			[2, 4, 6]
		]);
		expect(f.centre).toEqual([1, 2, 3]);
		expect(f.radius).toBeCloseTo(Math.hypot(1, 2, 3));
	});

	it('viewAlong points a direction at the viewer, from above', () => {
		for (const d of [
			[1, 2, 3],
			[0.3, -0.8, -0.2],
			[0, 0, 1],
			[-1, 0, 0]
		]) {
			const view = viewAlong(d);
			expect(view.pitch).toBeGreaterThanOrEqual(0);
			const q = project3d(d, c, view);
			expect(q.x).toBeCloseTo(0, 10);
			expect(q.y).toBeCloseTo(0, 10);
			expect(Math.abs(q.depth)).toBeCloseTo(Math.hypot(d[0], d[1], d[2]), 10);
		}
	});
});
