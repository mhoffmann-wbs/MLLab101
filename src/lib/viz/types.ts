/** The part of a d3 continuous scale (linear, log, sqrt…) that the axes and marks need. */
export interface ContinuousScale {
	(value: number): number;
	ticks(count?: number): number[];
	range(): number[];
	domain(): number[];
}

/** A continuous scale that can also map pixels back to data values. */
export interface InvertibleScale extends ContinuousScale {
	invert(pixel: number): number;
}
