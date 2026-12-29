<!--
	Rent against size for the district flats, with one line per district (the model) and the
	district markers. `overlay` draws on top, e.g. draggable handles.
-->
<script lang="ts">
	import type { Snippet } from 'svelte';
	import { scaleLinear, type ScaleLinear } from 'd3';
	import { currentLang } from '#lib/i18n/index.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import {
		colors,
		data,
		dodge,
		DISTRICTS,
		markerPath,
		names,
		RENT_DOMAIN,
		SIZE_DOMAIN,
		type Pt
	} from './districts.ts';

	let {
		lines,
		color,
		legend,
		overlay
	}: {
		/** One line per district, in DISTRICTS order. */
		lines: Pt[][];
		color: string;
		/** Legend entry for the lines. */
		legend: string;
		overlay?: Snippet<
			[
				{
					x: ScaleLinear<number, number>;
					y: ScaleLinear<number, number>;
					innerWidth: number;
					innerHeight: number;
				}
			]
		>;
	} = $props();

	const text = {
		en: {
			xAxis: 'Living area (m²)',
			yAxis: 'Rent per month (€)',
			chart:
				'Scatter plot of flat size against rent. Each district has its own marker shape and colour. Four parallel lines show the model for each district.'
		},
		de: {
			xAxis: 'Wohnfläche (m²)',
			yAxis: 'Miete pro Monat (€)',
			chart:
				'Streudiagramm von Wohnfläche gegen Miete. Jeder Stadtteil hat eine eigene Markerform und Farbe. Vier parallele Geraden zeigen das Modell für jeden Stadtteil.'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fmtNum = (v: number) => String(v);
	const ink = $derived(color === 'var(--series-2)' ? 'var(--series-2-ink)' : 'var(--ink-2)');

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 400)));
</script>

<div class="plot" bind:clientWidth={boxWidth}>
	<Chart label={L.chart} height={chartHeight} margin={{ top: 16, right: 76, bottom: 44, left: 62 }}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const x = scaleLinear().domain(SIZE_DOMAIN).range([0, innerWidth])}
			{@const y = scaleLinear().domain(RENT_DOMAIN).range([innerHeight, 0])}
			<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
			<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtNum} />
			{@const labs = dodge(lines.map((p) => (p.length ? y(p[1].y) : null)))}
			{#each DISTRICTS as d, k (d)}
				{@const pts = lines[k]}
				<Line points={pts} xScale={x} yScale={y} {color} width={2.5} />
				{#if pts.length}
					<text class="lab" style:fill={ink} x={x(pts[1].x) + 5} y={labs[k]} dy="0.32em"
						>{names[lang][d]}</text
					>
				{/if}
			{/each}
			{#each data as d, i (i)}
				<path
					class="pt"
					d={markerPath(d.district)}
					transform="translate({x(d.size)},{y(d.rent)})"
					fill={colors[d.district]}
				/>
			{/each}
			{@render overlay?.({ x, y, innerWidth, innerHeight })}
		{/snippet}
	</Chart>
	<ul class="legend">
		{#each DISTRICTS as d (d)}
			<li>
				<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
					><path d={markerPath(d, 60)} fill={colors[d]} class="pt" /></svg
				>{names[lang][d]}
			</li>
		{/each}
		<li>
			<svg width="22" height="14" viewBox="0 0 22 14" aria-hidden="true"
				><line x1="1" x2="21" y1="7" y2="7" stroke={color} stroke-width="2.5" /></svg
			>{legend}
		</li>
	</ul>
</div>

<style>
	.plot {
		min-width: 0;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1.2;
	}
	.lab {
		font-size: 0.72rem;
		font-weight: 600;
	}
	.legend {
		list-style: none;
		margin: 0.3rem 0 0;
		padding: 0;
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.legend li {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}
</style>
