<script lang="ts">
	import { area } from 'd3';
	import type { ContinuousScale } from './types';

	let {
		data,
		xScale,
		yScale,
		color = 'var(--series-1)',
		opacity = 0.13
	}: {
		data: { x: number; y0: number; y1: number }[];
		xScale: ContinuousScale;
		yScale: ContinuousScale;
		color?: string;
		opacity?: number;
	} = $props();

	const d = $derived(
		area<{ x: number; y0: number; y1: number }>()
			.x((p) => xScale(p.x))
			.y0((p) => yScale(p.y0))
			.y1((p) => yScale(p.y1))(data)
	);
</script>

{#if d}<path {d} fill={color} fill-opacity={opacity} />{/if}
