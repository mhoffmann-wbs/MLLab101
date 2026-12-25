<!--
	Horizontal waterfall of probabilities: one row per step, a bar from the running value before the
	step to the value after it, the base value and the prediction as vertical lines.
-->
<script lang="ts" module>
	export interface WaterfallRow {
		label: string;
		/** Value before the step; null leaves the row empty. */
		from: number | null;
		to: number | null;
		/** Formatted contribution shown next to the bar. */
		text: string;
	}
</script>

<script lang="ts">
	import { scaleLinear } from 'd3';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';

	let {
		rows,
		base,
		prediction,
		baseLabel,
		predictionLabel,
		color,
		label,
		xLabel,
		format
	}: {
		rows: WaterfallRow[];
		base: number;
		prediction: number;
		baseLabel: string;
		predictionLabel: string;
		color: string;
		label: string;
		xLabel: string;
		format: (v: number) => string;
	} = $props();

	const ROW = 32;
	let boxWidth = $state(0);
	const narrow = $derived(boxWidth < 520);
</script>

<div bind:clientWidth={boxWidth}>
	<Chart
		{label}
		height={rows.length * ROW + 92}
		margin={{ top: 46, right: 16, bottom: 44, left: narrow ? 112 : 128 }}
	>
		{#snippet children({ innerWidth, innerHeight })}
			{@const x = scaleLinear().domain([0, 1]).range([0, innerWidth])}
			<AxisX scale={x} {innerHeight} ticks={5} label={xLabel} format={(v) => format(v)} />
			{#each [0.2, 0.4, 0.6, 0.8] as g (g)}
				<line class="grid" x1={x(g)} x2={x(g)} y2={innerHeight} />
			{/each}
			<line class="ref" x1={x(base)} x2={x(base)} y1="-12" y2={innerHeight} />
			<line class="ref pred" x1={x(prediction)} x2={x(prediction)} y1="-26" y2={innerHeight} />
			<text
				class="refLabel"
				x={x(base)}
				y="-16"
				text-anchor={x(base) > innerWidth - 60 ? 'end' : 'middle'}>{baseLabel}</text
			>
			<text
				class="refLabel strong"
				x={x(prediction)}
				y="-30"
				text-anchor={x(prediction) > innerWidth - 60 ? 'end' : 'middle'}
			>
				{predictionLabel}
			</text>
			{#each rows as r, i (i)}
				{@const cy = i * ROW + ROW / 2 + 4}
				<text class="rowLabel" class:empty={r.from === null} x="-10" y={cy + 4} text-anchor="end">
					{r.label}
				</text>
				{#if r.from !== null && r.to !== null}
					{@const lo = Math.min(x(r.from), x(r.to))}
					{@const hi = Math.max(x(r.from), x(r.to))}
					<rect
						class="bar"
						x={lo}
						y={cy - 10}
						width={Math.max(hi - lo, 1.5)}
						height="20"
						rx="2"
						fill={color}
					/>
					{#if hi > innerWidth - 56}
						<text class="val" x={lo - 6} y={cy + 4} text-anchor="end">{r.text}</text>
					{:else}
						<text class="val" x={hi + 6} y={cy + 4}>{r.text}</text>
					{/if}
					{#if i < rows.length - 1 && rows[i + 1].from !== null}
						<line class="conn" x1={x(r.to)} x2={x(r.to)} y1={cy + 10} y2={cy + ROW - 10} />
					{/if}
				{:else}
					<line class="slot" x1="0" x2={innerWidth} y1={cy} y2={cy} />
				{/if}
			{/each}
		{/snippet}
	</Chart>
</div>

<style>
	.grid {
		stroke: var(--grid);
		stroke-width: 1;
	}
	.ref {
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 4 4;
	}
	.ref.pred {
		stroke: var(--ink);
		stroke-dasharray: none;
	}
	.refLabel {
		font-size: 12px;
		fill: var(--ink-2);
	}
	.refLabel.strong {
		fill: var(--ink);
		font-weight: 700;
	}
	.rowLabel {
		font-size: 12.5px;
		fill: var(--ink);
	}
	.rowLabel.empty {
		fill: var(--ink-2);
	}
	.bar {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.val {
		font-size: 12px;
		font-variant-numeric: tabular-nums;
		fill: var(--ink);
	}
	.conn {
		stroke: var(--ink-2);
		stroke-width: 1;
	}
	.slot {
		stroke: var(--grid);
		stroke-width: 1;
		stroke-dasharray: 2 4;
	}
</style>
