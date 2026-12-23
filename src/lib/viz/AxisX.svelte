<script lang="ts">
	import type { ContinuousScale } from './types';

	let {
		scale,
		innerHeight,
		tickValues,
		ticks = 6,
		format = (v: number) => String(v),
		label,
		grid = false
	}: {
		scale: ContinuousScale;
		/** Explicit tick positions; overrides `ticks`. */
		tickValues?: number[];
		innerHeight: number;
		ticks?: number;
		format?: (v: number) => string;
		label?: string;
		grid?: boolean;
	} = $props();

	const [r0, r1] = $derived(scale.range());
	const values = $derived(tickValues ?? scale.ticks(ticks));
</script>

<g class="axis" transform="translate(0,{innerHeight})">
	<line x1={r0} x2={r1} class="baseline" />
	{#each values as v (v)}
		{@const x = scale(v)}
		{#if grid}<line x1={x} x2={x} y1={-innerHeight} y2={0} class="grid" />{/if}
		<line x1={x} x2={x} y2={5} class="tick" />
		<text {x} y={18} text-anchor="middle">{format(v)}</text>
	{/each}
	{#if label}
		<text class="label" x={(r0 + r1) / 2} y={38} text-anchor="middle">{label}</text>
	{/if}
</g>

<style>
	.baseline,
	.tick {
		stroke: var(--axis);
	}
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
