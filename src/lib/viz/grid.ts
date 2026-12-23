import { contours, geoPath, geoTransform } from 'd3';

/**
 * Samples f at the centres of an nx × ny grid over the plot area. Row 0 is the *top* row
 * (largest y), matching SVG and d3-contour's layout. Returns values in row-major order.
 */
export function sampleGrid<T>(
	f: (x: number, y: number) => T,
	[x0, x1]: [number, number],
	[y0, y1]: [number, number],
	nx: number,
	ny: number
): T[] {
	const values = new Array<T>(nx * ny);
	for (let r = 0; r < ny; r++) {
		const y = y1 - ((r + 0.5) / ny) * (y1 - y0);
		for (let c = 0; c < nx; c++) {
			const x = x0 + ((c + 0.5) / nx) * (x1 - x0);
			values[r * nx + c] = f(x, y);
		}
	}
	return values;
}

/**
 * SVG path strings for the iso-lines of a sampled grid at the given thresholds, scaled to
 * width × height pixels (one path per threshold, a filled region "≥ threshold").
 */
export function contourPaths(
	values: number[],
	nx: number,
	ny: number,
	thresholds: number[],
	width: number,
	height: number
): string[] {
	// d3-contour treats sample (c, r) as the unit cell [c, c+1] × [r, r+1], so grid units map
	// straight onto pixels. Its polygons are closed along the grid border; callers that only want
	// the iso-lines clip to just inside the plot area.
	const project = geoTransform({
		point(x, y) {
			this.stream.point((x / nx) * width, (y / ny) * height);
		}
	});
	const path = geoPath(project);
	return contours()
		.size([nx, ny])
		.thresholds(thresholds)(values)
		.map((g) => path(g) ?? '');
}

/** `count` thresholds spaced evenly on a log scale between lo and hi (both > 0). */
export function logThresholds(lo: number, hi: number, count: number): number[] {
	const a = Math.log(Math.max(lo, 1e-12));
	const b = Math.log(Math.max(hi, lo * 1.0001, 1e-12));
	return Array.from({ length: count }, (_, i) => Math.exp(a + ((i + 1) / (count + 1)) * (b - a)));
}
