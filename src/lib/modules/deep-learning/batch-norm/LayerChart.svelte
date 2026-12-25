<!-- A log-scale chart with one value per layer (1 … n) and one line per series: spreads or gradient sizes. -->
<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';

	let {
		label,
		series,
		domain,
		xLabel,
		yLabel,
		marker = null,
		height = 240
	}: {
		/** Accessible description. */
		label: string;
		series: { label: string; color: string; dashed?: boolean; values: number[] }[];
		/** Lowest and highest value of the log axis (powers of ten). */
		domain: [number, number];
		xLabel: string;
		yLabel: string;
		/** A layer (1-based) to mark with a vertical guide. */
		marker?: number | null;
		height?: number;
	} = $props();

	const n = $derived(series[0]?.values.length ?? 1);
	const sup = (e: number) =>
		String(e)
			.replace('-', '⁻')
			.replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+d]);
	const decades = $derived(
		Array.from(
			{ length: Math.round(Math.log10(domain[1] / domain[0])) + 1 },
			(_, i) => domain[0] * 10 ** i
		)
	);
	const clamp = (v: number) => Math.min(domain[1], Math.max(domain[0], v));
</script>

<Chart {label} {height} margin={{ top: 10, right: 14, bottom: 42, left: 62 }}>
	{#snippet children({ innerWidth, innerHeight })}
		{@const x = scaleLinear()
			.domain([1, Math.max(n, 2)])
			.range([8, innerWidth - 8])}
		{@const y = scaleLog().domain(domain).range([innerHeight, 0])}
		<AxisY
			scale={y}
			{innerWidth}
			label={yLabel}
			tickValues={decades}
			format={(v) => '10' + sup(Math.round(Math.log10(v)))}
		/>
		<AxisX
			scale={x}
			{innerHeight}
			label={xLabel}
			tickValues={Array.from({ length: n }, (_, i) => i + 1)}
		/>
		{#if marker !== null}
			<line class="guide" x1={x(marker)} x2={x(marker)} y1="0" y2={innerHeight} />
		{/if}
		{#each series as s (s.label)}
			<Line
				points={s.values.map((v, i) => ({ x: i + 1, y: clamp(v) }))}
				xScale={x}
				yScale={y}
				color={s.color}
				dashed={s.dashed}
			/>
			{#each s.values as v, i (i)}
				<circle class="pt" cx={x(i + 1)} cy={y(clamp(v))} r="3.5" fill={s.color} />
			{/each}
		{/each}
	{/snippet}
</Chart>
<Legend items={series.map((s) => ({ label: s.label, color: s.color, dashed: s.dashed }))} />

<style>
	.guide {
		stroke: var(--axis);
		stroke-dasharray: 4 3;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
</style>
