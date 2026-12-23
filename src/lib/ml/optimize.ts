/**
 * Nelder–Mead simplex minimisation for small, derivative-free problems (fitting smoothing
 * parameters or MA terms). Deterministic: the start simplex steps `step` along each axis.
 */
export function nelderMead(
	f: (x: number[]) => number,
	start: number[],
	{
		step = 0.1,
		maxIter = 2000,
		tol = 1e-12
	}: { step?: number; maxIter?: number; tol?: number } = {}
): { x: number[]; value: number; iterations: number } {
	const n = start.length;
	let simplex = [
		start.slice(),
		...start.map((_, i) => start.map((v, j) => (i === j ? v + step : v)))
	];
	let values = simplex.map(f);
	let iter = 0;
	for (; iter < maxIter; iter++) {
		const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
		simplex = order.map((i) => simplex[i]);
		values = order.map((i) => values[i]);
		if (Math.abs(values[n] - values[0]) <= tol * (Math.abs(values[0]) + tol)) {
			const spread = Math.max(
				...simplex.map((p) => Math.max(...p.map((v, j) => Math.abs(v - simplex[0][j]))))
			);
			if (spread < 1e-10) break;
		}
		const centroid = start.map((_, j) => simplex.slice(0, n).reduce((s, p) => s + p[j], 0) / n);
		const along = (t: number) => centroid.map((c, j) => c + t * (simplex[n][j] - c));
		const reflected = along(-1);
		const fr = f(reflected);
		if (fr < values[0]) {
			const expanded = along(-2);
			const fe = f(expanded);
			[simplex[n], values[n]] = fe < fr ? [expanded, fe] : [reflected, fr];
		} else if (fr < values[n - 1]) {
			[simplex[n], values[n]] = [reflected, fr];
		} else {
			const contracted = fr < values[n] ? along(-0.5) : along(0.5);
			const fc = f(contracted);
			if (fc < Math.min(fr, values[n])) [simplex[n], values[n]] = [contracted, fc];
			else {
				for (let i = 1; i <= n; i++) {
					simplex[i] = simplex[i].map((v, j) => simplex[0][j] + 0.5 * (v - simplex[0][j]));
					values[i] = f(simplex[i]);
				}
			}
		}
	}
	const best = values.indexOf(Math.min(...values));
	return { x: simplex[best], value: values[best], iterations: iter };
}
