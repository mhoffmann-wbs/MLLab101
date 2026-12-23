import { bin } from 'd3';

export interface Bin {
	x0: number;
	x1: number;
	count: number;
}

/**
 * Bin values into `{x0, x1, count}`. `thresholds` is either a bin count or explicit
 * bin edges (inner edges, as in d3.bin). `domain` fixes the outer edges.
 */
export function binValues(
	values: number[],
	thresholds: number[] | number,
	domain?: [number, number]
): Bin[] {
	const b = bin<number, number>();
	if (typeof thresholds === 'number') b.thresholds(thresholds);
	else b.thresholds(thresholds);
	if (domain) b.domain(domain);
	return b(values).map((d) => ({ x0: d.x0 ?? 0, x1: d.x1 ?? 0, count: d.length }));
}
