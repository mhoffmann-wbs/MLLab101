/** Value bands for the regression examples: shading of predictions and of the data points. */

/** Index of the band a value falls into: 0 below the first edge, edges.length above the last. */
export function bandOf(v: number, edges: readonly number[]): number {
	let b = 0;
	while (b < edges.length && v >= edges[b]) b++;
	return b;
}

/**
 * Band colour from light to strong series-1, mixed with the surface so both themes work. The
 * background uses a pale range (`from`/`to` in %), the data points a strong one so they stand out.
 */
export const bandColor = (band: number, count: number, from = 8, to = 62) =>
	`color-mix(in oklab, var(--series-1) ${Math.round(from + ((to - from) * band) / Math.max(1, count - 1))}%, var(--surface))`;

/** Colour of a data point in band `band`: the same scale, but strong. */
export const pointColor = (band: number, count: number) => bandColor(band, count, 30, 100);
