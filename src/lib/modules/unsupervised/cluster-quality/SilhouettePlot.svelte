<!--
	Silhouette diagram: one horizontal bar per point, grouped by cluster and sorted from the
	highest value down; the dashed line is the mean (the silhouette score).
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';

	let {
		values,
		labels,
		color,
		selected = null,
		onselect,
		label,
		meanLabel
	}: {
		/** Silhouette per point. */
		values: number[];
		labels: number[];
		color: (cluster: number) => string;
		selected?: number | null;
		onselect?: (index: number) => void;
		label: string;
		/** Text beside the mean line, e.g. "mean 0.62". */
		meanLabel: string;
	} = $props();

	const lang = $derived(currentLang());
	const BAR = 4;
	const GAP = 6;
	/** Rows top to bottom: clusters in id order, each sorted by value (highest first). */
	const rows = $derived.by(() => {
		const ids = [...new Set(labels)].sort((a, b) => a - b);
		const out: { i: number; y: number; cluster: number }[] = [];
		const groups: { cluster: number; y0: number; y1: number }[] = [];
		let y = 0;
		for (const c of ids) {
			const members = labels
				.map((l, i) => (l === c ? i : -1))
				.filter((i) => i >= 0)
				.sort((a, b) => values[b] - values[a]);
			const y0 = y;
			for (const i of members) {
				out.push({ i, y, cluster: c });
				y += BAR;
			}
			groups.push({ cluster: c, y0, y1: y });
			y += GAP;
		}
		return { out, groups, height: y - GAP };
	});
	const mean = $derived(values.reduce((s, v) => s + v, 0) / Math.max(values.length, 1));
	const lo = $derived(Math.min(-0.25, Math.floor(Math.min(...values) * 4) / 4));
	const margin = { top: 18, right: 12, bottom: 30, left: 22 };
</script>

<Chart {label} height={rows.height + margin.top + margin.bottom} {margin}>
	{#snippet children({ innerWidth, innerHeight })}
		{@const x = scaleLinear().domain([lo, 1]).range([0, innerWidth])}
		<AxisX scale={x} {innerHeight} ticks={5} format={(v) => fmt(lang, v, 1)} />
		{#each rows.groups as g (g.cluster)}
			<text class="gl" x={-6} y={(g.y0 + g.y1) / 2} dy="0.35em" style="--c: {color(g.cluster)}"
				>{g.cluster + 1}</text
			>
		{/each}
		{#each rows.out as r (r.i)}
			{@const v = values[r.i]}
			<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
			<rect
				class="bar"
				class:sel={selected === r.i}
				x={Math.min(x(0), x(v))}
				y={r.y}
				width={Math.max(Math.abs(x(v) - x(0)), 1)}
				height={BAR - 0.6}
				style="--c: {color(r.cluster)}"
				onclick={() => onselect?.(r.i)}
			/>
		{/each}
		<line class="zero" x1={x(0)} x2={x(0)} y1={0} y2={innerHeight} />
		<line class="mean" x1={x(mean)} x2={x(mean)} y1={-12} y2={innerHeight} />
		<text
			class="ml"
			x={x(mean) + (mean > 0.6 ? -4 : 4)}
			y={-7}
			text-anchor={mean > 0.6 ? 'end' : 'start'}>{meanLabel}</text
		>
		{#if selected !== null}
			{@const r = rows.out.find((o) => o.i === selected)}
			{#if r}
				<rect
					class="ring"
					x={Math.min(x(0), x(values[r.i])) - 2}
					y={r.y - 2}
					width={Math.abs(x(values[r.i]) - x(0)) + 4}
					height={BAR + 3}
				/>
			{/if}
		{/if}
	{/snippet}
</Chart>

<style>
	.bar {
		fill: var(--c);
		cursor: pointer;
	}
	.bar.sel {
		fill: var(--ink);
	}
	.ring {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
		pointer-events: none;
	}
	.zero {
		stroke: var(--ink-2);
		stroke-width: 1;
	}
	.mean {
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
	}
	.ml {
		font-size: 0.75rem;
		fill: var(--ink);
		font-weight: 600;
		paint-order: stroke;
		stroke: var(--surface-2);
		stroke-width: 3;
	}
	.gl {
		font-size: 0.75rem;
		font-weight: 700;
		text-anchor: end;
		fill: var(--ink);
	}
</style>
