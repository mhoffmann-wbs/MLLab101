<!-- Stem chart of autocorrelations at lags 1…n with the ±1.96/√n band; stems outside the band are filled. -->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';

	let {
		values,
		band,
		label,
		title,
		lagLabel,
		color = 'var(--series-1)',
		height = 170
	}: {
		/** Values for lags 1 … values.length. */
		values: number[];
		band: number;
		label: string;
		title: string;
		lagLabel: string;
		color?: string;
		height?: number;
	} = $props();

	const lang = $derived(currentLang());
</script>

<div class="stems">
	<p class="title">{title}</p>
	<Chart {label} {height} margin={{ top: 6, right: 8, bottom: 44, left: 44 }}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const x = scaleLinear()
				.domain([0.5, values.length + 0.5])
				.range([0, innerWidth])}
			{@const y = scaleLinear().domain([-1, 1]).range([innerHeight, 0])}
			<AxisY scale={y} {innerWidth} ticks={5} grid format={(v) => fmt(lang, v, 1)} />
			<AxisX
				scale={x}
				{innerHeight}
				tickValues={[1, 5, 10, 15, 20]}
				label={lagLabel}
				format={(v) => String(v)}
			/>
			<rect class="band" x={0} width={innerWidth} y={y(band)} height={y(-band) - y(band)} />
			<line class="zero" x1={0} x2={innerWidth} y1={y(0)} y2={y(0)} />
			{#each values as v, i (i)}
				{@const out = Math.abs(v) > band}
				<line class="stem" x1={x(i + 1)} x2={x(i + 1)} y1={y(0)} y2={y(v)} stroke={color} />
				<circle
					class="head"
					class:out
					cx={x(i + 1)}
					cy={y(v)}
					r="3.5"
					stroke={color}
					fill={out ? color : 'var(--surface)'}
				/>
			{/each}
		{/snippet}
	</Chart>
</div>

<style>
	.stems {
		min-width: 0;
	}
	.stems p.title {
		margin: 0 0 0.15rem;
		font-size: 0.9rem;
		font-weight: 600;
	}
	.band {
		fill: color-mix(in srgb, var(--ink-2) 14%, transparent);
	}
	.zero {
		stroke: var(--axis);
	}
	.stem {
		stroke-width: 1.5;
	}
	.head {
		stroke-width: 1.5;
	}
</style>
