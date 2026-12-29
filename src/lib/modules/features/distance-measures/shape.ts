import type { Metric } from '#lib/ml/knn.ts';

type Scale = (v: number) => number;

/**
 * SVG path of every point at distance `r` from `q` under a measure, in data coordinates mapped
 * through `x`/`y`: a circle (Euclidean), a diamond (Manhattan), a square (Chebyshev), the
 * superellipse |dx|ᵖ + |dy|ᵖ = rᵖ in between (Minkowski), and for cosine the wedge of all
 * directions from the origin within the angle that gives cosine distance r.
 */
export function reachPath(
	metric: Metric,
	p: number,
	q: readonly number[],
	r: number,
	x: Scale,
	y: Scale,
	steps = 240
): string {
	const pts: [number, number][] = [];
	if (metric === 'cosine') {
		const phi = Math.atan2(q[1], q[0]);
		const theta = Math.acos(Math.min(1, Math.max(-1, 1 - r)));
		const far = 50; // beyond any plot edge; the chart clips it
		pts.push([0, 0]);
		const n = Math.max(2, Math.ceil((steps * theta) / Math.PI));
		for (let i = 0; i <= n; i++) {
			const a = phi - theta + (2 * theta * i) / n;
			pts.push([far * Math.cos(a), far * Math.sin(a)]);
		}
	} else if (metric === 'chebyshev') {
		for (const [dx, dy] of [
			[1, 1],
			[-1, 1],
			[-1, -1],
			[1, -1]
		])
			pts.push([q[0] + r * dx, q[1] + r * dy]);
	} else {
		const pp = metric === 'manhattan' ? 1 : metric === 'euclidean' ? 2 : p;
		for (let i = 0; i < steps; i++) {
			const t = (2 * Math.PI * i) / steps;
			const c = Math.cos(t);
			const s = Math.sin(t);
			pts.push([
				q[0] + r * Math.sign(c) * Math.abs(c) ** (2 / pp),
				q[1] + r * Math.sign(s) * Math.abs(s) ** (2 / pp)
			]);
		}
	}
	return 'M' + pts.map(([a, b]) => `${x(a).toFixed(2)},${y(b).toFixed(2)}`).join('L') + 'Z';
}
