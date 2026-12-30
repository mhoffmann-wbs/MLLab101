<!--
	One small chart per score: its value for the best K-Means fit at each k. The current k is
	ringed; the k each score prefers is filled (inertia has no best k, only a bend). An optional
	green diamond marks your own grouping at its number of groups.
-->
<script lang="ts" module>
	export interface KScore {
		title: string;
		/** Accessible description of the chart. */
		label: string;
		/** Value per k; NaN where it is not defined (k = 1). */
		values: { k: number; v: number }[];
		best: 'max' | 'min' | null;
		/** Text under the chart, e.g. "best: k = 3" or "look for the bend". */
		note: (bestK: number | null) => string;
		digits: number;
		/** The score of your grouping, drawn at `yoursK`; NaN or missing draws nothing. */
		yours?: number;
	}
</script>

<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';

	let {
		scores,
		k,
		yoursK = null
	}: { scores: KScore[]; k: number; yoursK?: number | null } = $props();
	const lang = $derived(currentLang());

	function bestK(s: KScore): number | null {
		if (!s.best) return null;
		const ok = s.values.filter((p) => Number.isFinite(p.v));
		if (!ok.length) return null;
		return ok.reduce((a, b) => ((s.best === 'max' ? b.v > a.v : b.v < a.v) ? b : a)).k;
	}
	const K_LO = $derived(Math.min(...scores.flatMap((s) => s.values.map((p) => p.k))));
	const K_HI = $derived(Math.max(...scores.flatMap((s) => s.values.map((p) => p.k))));
</script>

<div class="grid">
	{#each scores as s (s.title)}
		{@const ok = s.values.filter((p) => Number.isFinite(p.v))}
		{@const b = bestK(s)}
		{@const mine = yoursK !== null && Number.isFinite(s.yours) ? s.yours! : null}
		{@const vs = [...ok.map((p) => p.v), ...(mine !== null ? [mine] : [])]}
		<figure>
			<figcaption>{s.title}</figcaption>
			<Chart label={s.label} height={130} margin={{ top: 8, right: 10, bottom: 26, left: 44 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([K_LO, K_HI]).range([0, innerWidth])}
					{@const y = scaleLinear()
						.domain([Math.min(0, ...vs), Math.max(...vs) || 1])
						.nice()
						.range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} ticks={3} grid format={(v) => fmt(lang, v, s.digits)} />
					<AxisX scale={x} {innerHeight} ticks={K_HI - K_LO} format={(v) => String(v)} />
					<Line
						points={ok.map((p) => ({ x: p.k, y: p.v }))}
						xScale={x}
						yScale={y}
						color="var(--series-1)"
					/>
					{#each ok as p (p.k)}
						<circle
							class="dot"
							class:best={p.k === b}
							cx={x(p.k)}
							cy={y(p.v)}
							r={p.k === b ? 5.5 : 3.5}
						/>
						{#if p.k === k}
							<circle class="cur" cx={x(p.k)} cy={y(p.v)} r="9" />
						{/if}
					{/each}
					{#if mine !== null && yoursK !== null}
						{@const cx = x(yoursK)}
						{@const cy = y(mine)}
						<path class="yours" d="M{cx},{cy - 6}L{cx + 6},{cy}L{cx},{cy + 6}L{cx - 6},{cy}Z" />
					{/if}
				{/snippet}
			</Chart>
			<p class="note" class:strong={b !== null}>{s.note(b)}</p>
		</figure>
	{/each}
</div>

<style>
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
		gap: 0.75rem 1rem;
	}
	figure {
		margin: 0;
		min-width: 0;
	}
	figcaption {
		font-size: 0.85rem;
		font-weight: 600;
	}
	.dot {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.dot.best {
		fill: var(--series-2);
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.cur {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.yours {
		fill: var(--series-3);
		stroke: var(--ink);
		stroke-width: 1.2;
	}
	.note {
		margin: 0;
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.note.strong {
		color: var(--ink);
	}
</style>
