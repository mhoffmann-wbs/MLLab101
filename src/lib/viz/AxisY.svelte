<script lang="ts">
	import type { ContinuousScale } from './types';

	let {
		scale,
		innerWidth,
		tickValues,
		ticks = 5,
		format = (v: number) => String(v),
		label,
		labelOffset = 40,
		grid = true
	}: {
		scale: ContinuousScale;
		/** Explicit tick positions; overrides `ticks`. */
		tickValues?: number[];
		innerWidth: number;
		ticks?: number;
		format?: (v: number) => string;
		label?: string;
		/** Distance of the rotated label from the axis line (px); raise it for wide tick labels. */
		labelOffset?: number;
		grid?: boolean;
	} = $props();

	const [r0, r1] = $derived(scale.range());
	const values = $derived(tickValues ?? scale.ticks(ticks));
</script>

<g class="axis">
	{#each values as v (v)}
		{@const y = scale(v)}
		{#if grid}<line x1={0} x2={innerWidth} y1={y} y2={y} class="grid" />{/if}
		<text x={-8} {y} dy="0.32em" text-anchor="end">{format(v)}</text>
	{/each}
	{#if label}
		<text
			class="label"
			transform="translate({-labelOffset},{(r0 + r1) / 2}) rotate(-90)"
			text-anchor="middle">{label}</text
		>
	{/if}
</g>

<style>
	.grid {
		stroke: var(--grid);
	}
	text {
		fill: var(--muted);
		font-size: 12px;
		font-variant-numeric: tabular-nums;
	}
	.label {
		fill: var(--ink-2);
		font-size: 13px;
	}
</style>
