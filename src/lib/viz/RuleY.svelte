<script lang="ts">
	import type { ContinuousScale } from './types';

	let {
		value,
		yScale,
		innerWidth,
		label,
		dashed = true,
		color = 'var(--ink-2)',
		labelAnchor = 'start'
	}: {
		value: number;
		yScale: ContinuousScale;
		innerWidth: number;
		label?: string;
		dashed?: boolean;
		color?: string;
		/** Put the label at the left ('start') or right ('end') end of the rule. */
		labelAnchor?: 'start' | 'end';
	} = $props();

	const y = $derived(yScale(value));
</script>

<line
	x1={0}
	x2={innerWidth}
	y1={y}
	y2={y}
	stroke={color}
	stroke-dasharray={dashed ? '5 4' : undefined}
/>
{#if label}
	<text x={labelAnchor === 'start' ? 4 : innerWidth - 4} y={y - 6} text-anchor={labelAnchor}
		>{label}</text
	>
{/if}

<style>
	text {
		font-size: 12px;
		fill: var(--ink-2);
	}
</style>
