<script lang="ts">
	import type { ContinuousScale } from './types';

	let {
		value,
		xScale,
		innerHeight,
		label,
		dashed = true,
		color = 'var(--ink-2)',
		side = 'auto'
	}: {
		value: number;
		xScale: ContinuousScale;
		innerHeight: number;
		label?: string;
		dashed?: boolean;
		color?: string;
		/** 'right' keeps the label right of the line unless it would run off the chart. */
		side?: 'auto' | 'right';
	} = $props();

	const x = $derived(xScale(value));
	const [r0, r1] = $derived(xScale.range());
	// Put the label on the side with more room so it is not cut off.
	const flip = $derived(side === 'right' ? x > r1 - 80 : x > (r0 + r1) / 2);
</script>

<line
	x1={x}
	x2={x}
	y1={0}
	y2={innerHeight}
	stroke={color}
	stroke-dasharray={dashed ? '5 4' : undefined}
/>
{#if label}
	<text x={flip ? x - 6 : x + 6} y={12} text-anchor={flip ? 'end' : 'start'}>{label}</text>
{/if}

<style>
	text {
		font-size: 12px;
		fill: var(--ink-2);
	}
</style>
