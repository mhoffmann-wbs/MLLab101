<script lang="ts">
	import { line } from 'd3';
	import type { ContinuousScale } from './types';

	let {
		points,
		xScale,
		yScale,
		color = 'var(--series-1)',
		dashed = false,
		width = 2
	}: {
		points: { x: number; y: number }[];
		xScale: ContinuousScale;
		yScale: ContinuousScale;
		color?: string;
		dashed?: boolean;
		width?: number;
	} = $props();

	const d = $derived(
		line<{ x: number; y: number }>()
			.x((p) => xScale(p.x))
			.y((p) => yScale(p.y))(points)
	);
</script>

{#if d}
	<path
		{d}
		fill="none"
		stroke={color}
		stroke-width={width}
		stroke-linejoin="round"
		stroke-linecap="round"
		stroke-dasharray={dashed ? '5 4' : undefined}
	/>
{/if}
