<!--
	A 2-D map of labelled points (e.g. digits in a latent space or on a t-SNE map): every point is a small disc, tinted by its class 0–9 and labelled with
	the class number (so colour is never the only cue). `overlay` draws on top (marker, paths).
-->
<script lang="ts">
	import type { Snippet } from 'svelte';
	import { scaleLinear } from 'd3';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import type { InvertibleScale } from '#lib/viz/types.ts';

	const TINT = [
		'var(--series-1)',
		'var(--series-2)',
		'var(--series-3)',
		'var(--series-4)',
		'var(--series-5)',
		'var(--series-6)',
		'var(--series-7)',
		'var(--series-8)',
		'var(--ink-2)',
		'var(--critical)'
	];

	let {
		codes,
		labels,
		xDomain,
		yDomain,
		label,
		xLabel,
		yLabel,
		height = 340,
		ringed = [],
		ringColor = 'var(--ink)',
		ringWidth = 1.5,
		overlay
	}: {
		codes: readonly (readonly number[])[];
		labels: readonly number[];
		xDomain: [number, number];
		yDomain: [number, number];
		label: string;
		xLabel: string;
		yLabel: string;
		height?: number;
		/** Indices of digits to circle. */
		ringed?: readonly number[];
		ringColor?: string;
		ringWidth?: number;
		overlay?: Snippet<
			[{ xs: InvertibleScale; ys: InvertibleScale; innerWidth: number; innerHeight: number }]
		>;
	} = $props();
</script>

<Chart {label} {height} margin={{ top: 10, right: 12, bottom: 42, left: 46 }}>
	{#snippet children({ innerWidth, innerHeight })}
		{@const xs = scaleLinear().domain(xDomain).range([0, innerWidth])}
		{@const ys = scaleLinear().domain(yDomain).range([innerHeight, 0])}
		<AxisY scale={ys} {innerWidth} ticks={6} label={yLabel} grid />
		<AxisX scale={xs} {innerHeight} ticks={6} label={xLabel} />
		{#each codes as c, i (i)}
			<g class="mark" aria-hidden="true">
				<circle
					cx={xs(c[0])}
					cy={ys(c[1])}
					r="8"
					fill="color-mix(in srgb, {TINT[labels[i]]} 38%, var(--surface))"
				/>
				<text x={xs(c[0])} y={ys(c[1])} dy="0.35em" text-anchor="middle">{labels[i]}</text>
			</g>
		{/each}
		{#each ringed as i (i)}
			<circle
				cx={xs(codes[i][0])}
				cy={ys(codes[i][1])}
				r="11"
				fill="none"
				stroke={ringColor}
				stroke-width={ringWidth}
			/>
		{/each}
		{@render overlay?.({ xs, ys, innerWidth, innerHeight })}
	{/snippet}
</Chart>

<style>
	text {
		font-size: 10px;
		fill: var(--ink);
		pointer-events: none;
	}
	circle {
		pointer-events: none;
	}
</style>
