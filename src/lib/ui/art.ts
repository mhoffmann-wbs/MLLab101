// Geometry helpers for tile illustrations (240 × 120 viewBox, see art.css).

export const ART_W = 240;
export const ART_H = 120;
/** y of the baseline (x axis) in the illustrations. */
export const BASE = 100;

/** SVG path through the given points. */
export function polyline(points: [number, number][]): string {
	return 'M' + points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join('L');
}

/**
 * Bell curve with its peak `peak` px above `base`, centred at `mu` with spread `sd` px, over [x0, x1].
 * With `closed`, the path runs back along the baseline so it can be filled.
 */
export function bell(
	mu: number,
	sd: number,
	peak: number,
	x0: number,
	x1: number,
	{ closed = false, base = BASE } = {}
): string {
	const pts: [number, number][] = [];
	for (let x = x0; x <= x1; x += 4)
		pts.push([x, base - peak * Math.exp(-0.5 * ((x - mu) / sd) ** 2)]);
	const line = polyline(pts);
	return closed ? `${line}L${x1},${base}L${x0},${base}Z` : line;
}
