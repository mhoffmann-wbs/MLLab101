<!--
	OPTICS' reachability plot: one bar per fix in the order OPTICS visits them, as high as its
	reachability distance. Valleys are dense groups, peaks the gaps between them. During the walk
	only the visited bars are drawn; at the end they take the colours of the extracted clusters.
	With ξ, the nested clusters ξ finds are drawn as brackets under the bars (the labelled ones in
	their colour).
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import type { OpticsResult } from '#lib/ml/optics.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';

	let {
		result,
		visited,
		final,
		labels,
		colorOf,
		eps,
		xi = null,
		label,
		axisLabel,
		orderLabel,
		yourEps,
		formatKm
	}: {
		result: OpticsResult;
		/** Number of fixes visited so far. */
		visited: number;
		final: boolean;
		/** Extracted cluster per fix (−1 = noise), shown at the end. */
		labels: number[];
		colorOf: (label: number) => string;
		/** Your ε, drawn as a dashed line (the DBSCAN cut). */
		eps: number;
		/** ξ hierarchy: [start, end] positions and the label each one got (−1 = none). */
		xi?: { clusters: [number, number][]; clusterLabels: number[] } | null;
		label: string;
		axisLabel: string;
		orderLabel: string;
		yourEps: string;
		formatKm: (v: number) => string;
	} = $props();

	const n = $derived(result.ordering.length);
	const plot = $derived(result.ordering.map((p) => result.reachability[p]));
	const top = $derived(
		Math.max(0.1, ...plot.filter(Number.isFinite), Number.isFinite(eps) ? eps : 0) * 1.08
	);
	/** Nesting depth of every ξ cluster (0 = not inside another). */
	const depth = $derived(
		xi
			? xi.clusters.map(
					([s, e], i) =>
						xi.clusters.filter(([s2, e2], j) => j !== i && s2 <= s && e <= e2 && (s2 < s || e < e2))
							.length
				)
			: []
	);
	const rows = $derived(final && xi && xi.clusters.length ? Math.max(...depth) + 1 : 0);
	const ROW = 6;
</script>

<Chart {label} height={210 + rows * ROW} margin={{ top: 8, right: 8, bottom: 22, left: 52 }}>
	{#snippet children({ innerWidth, innerHeight })}
		{@const plotH = innerHeight - (rows ? rows * ROW + 6 : 0)}
		{@const sx = scaleLinear().domain([0, n]).range([0, innerWidth])}
		{@const sy = scaleLinear().domain([0, top]).range([plotH, 0]).clamp(true)}
		{@const w = Math.max(1, sx(1) - sx(0) - 0.6)}
		<AxisY scale={sy} {innerWidth} ticks={4} label={axisLabel} format={formatKm} />
		{#each plot.slice(0, visited) as r, i (i)}
			{@const p = result.ordering[i]}
			{@const inf = !Number.isFinite(r)}
			<rect
				class="bar"
				class:inf
				class:now={!final && i === visited - 1}
				class:noise={final && labels[p] < 0}
				x={sx(i)}
				y={sy(inf ? top : r)}
				width={w}
				height={plotH - sy(inf ? top : r)}
				style:--c={final && labels[p] >= 0 ? colorOf(labels[p]) : 'var(--ink-2)'}
			/>
		{/each}
		{#if final && xi}
			{#each xi.clusters as [s, e], i (i)}
				{@const yy = plotH + 6 + depth[i] * ROW}
				<line
					class="bracket"
					class:kept={xi.clusterLabels[i] >= 0}
					x1={sx(s) + 0.5}
					x2={sx(e + 1) - 0.5}
					y1={yy}
					y2={yy}
					style:--c={xi.clusterLabels[i] >= 0 ? colorOf(xi.clusterLabels[i]) : 'var(--ink-2)'}
				/>
			{/each}
		{/if}
		<RuleY
			value={eps}
			yScale={sy}
			{innerWidth}
			label={yourEps}
			labelAnchor="start"
			color="var(--series-2)"
			dashed
		/>
		<text class="xlabel" x={innerWidth / 2} y={innerHeight + 16} text-anchor="middle"
			>{orderLabel}</text
		>
	{/snippet}
</Chart>

<style>
	.bar {
		fill: var(--c);
	}
	.bar.inf {
		opacity: 0.35;
	}
	.bar.noise {
		opacity: 0.45;
	}
	.bar.now {
		fill: var(--ink);
	}
	.bracket {
		stroke: var(--c);
		stroke-width: 3;
		opacity: 0.45;
	}
	.bracket.kept {
		opacity: 1;
	}
	.xlabel {
		font-size: 12px;
		fill: var(--ink-2);
	}
</style>
