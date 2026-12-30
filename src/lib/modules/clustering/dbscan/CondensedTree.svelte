<!--
	HDBSCAN's condensed tree as an icicle: every cluster is a bar that starts where it splits off its
	parent, narrows by one unit for every fix that falls out, and ends where it splits or empties.
	ε shrinks downward on a log scale, so sparse and dense clusters both get room. While the
	sweep runs only the part above the current level is drawn; at the end the kept clusters are
	filled and carry their stability.
-->
<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import type { HdbscanResult } from '#lib/ml/hdbscan.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';

	let {
		result,
		lambda,
		lambdaMin,
		lambdaMax,
		final,
		colorOf,
		eps,
		label,
		axisLabel,
		yourEps,
		formatEps,
		formatStability
	}: {
		result: HdbscanResult;
		/** Current level of the sweep (null at the selection step). */
		lambda: number | null;
		/** Top and bottom of the chart (λ = 1/ε). */
		lambdaMin: number;
		lambdaMax: number;
		final: boolean;
		/** Fill colour of a condensed cluster. */
		colorOf: (id: number) => string;
		/** Your DBSCAN ε, drawn as a dashed line. */
		eps: number;
		label: string;
		axisLabel: string;
		yourEps: string;
		formatEps: (v: number) => string;
		formatStability: (v: number) => string;
	} = $props();

	const uid = $props.id();
	const N = $derived(result.leaves.length);

	/** Left edge of every cluster's slot; children sit side by side, centred under their parent. */
	const left = $derived.by(() => {
		const x = [0];
		for (const c of result.clusters) {
			const kids = c.children.map((k) => result.clusters[k]);
			let at = x[c.id] + (c.size - kids.reduce((s, k) => s + k.size, 0)) / 2;
			for (const k of kids) {
				x[k.id] = at;
				at += k.size;
			}
		}
		return x;
	});

	/** Outline of a cluster as (half-width, λ) steps from birth to death. */
	function outline(id: number): [number, number][] {
		const c = result.clusters[id];
		const drops = c.drops.map((d) => d.lambda).sort((a, b) => a - b);
		const steps: [number, number][] = [[c.size, c.birth]];
		let w = c.size;
		for (let i = 0; i < drops.length;) {
			const l = drops[i];
			let j = i;
			while (j < drops.length && drops[j] === l) j++;
			steps.push([w, l]);
			w -= j - i;
			steps.push([w, l]);
			i = j;
		}
		steps.push([w, c.death]);
		return steps;
	}

	const TICKS = [5, 2, 1, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005];
</script>

<Chart {label} height={250} margin={{ top: 8, right: 8, bottom: 10, left: 60 }}>
	{#snippet children({ innerWidth, innerHeight })}
		{@const sx = scaleLinear().domain([0, N]).range([0, innerWidth])}
		{@const sy = scaleLog().domain([lambdaMin, lambdaMax]).range([0, innerHeight]).clamp(true)}
		{@const cut = lambda === null ? innerHeight : sy(lambda)}
		<AxisY
			scale={sy}
			{innerWidth}
			tickValues={TICKS.map((e) => 1 / e).filter((l) => l >= lambdaMin && l <= lambdaMax)}
			labelOffset={48}
			format={(l) => formatEps(1 / l)}
			label={axisLabel}
		/>
		<clipPath id="{uid}-above"><rect x="0" y="0" width={innerWidth} height={cut} /></clipPath>
		<clipPath id="{uid}-plot"><rect x="0" y="0" width={innerWidth} height={innerHeight} /></clipPath
		>
		<g clip-path="url(#{uid}-{final ? 'plot' : 'above'})">
			{#each result.clusters as c (c.id)}
				{@const cx = left[c.id] + c.size / 2}
				{@const steps = outline(c.id)}
				{@const pts = [
					...steps.map(([w, l]) => `${sx(cx - w / 2)},${sy(l)}`),
					...steps.toReversed().map(([w, l]) => `${sx(cx + w / 2)},${sy(l)}`)
				]}
				<polygon
					class="bar"
					class:root={c.id === 0}
					class:kept={final && c.selected}
					class:dim={final && !c.selected}
					points={pts.join(' ')}
					style:--c={colorOf(c.id)}
				/>
			{/each}
		</g>
		{#if final}
			{#each result.selected as id (id)}
				{@const c = result.clusters[id]}
				{@const w = sx(c.size) - sx(0)}
				{#if w >= 18 && sy(c.birth) < innerHeight - 14}
					<text class="stab" x={sx(left[id] + c.size / 2)} y={sy(c.birth) + 12} text-anchor="middle"
						>{formatStability(c.stability)}</text
					>
				{/if}
			{/each}
		{/if}
		{#if 1 / eps >= lambdaMin && 1 / eps <= lambdaMax}
			<RuleY
				value={1 / eps}
				yScale={sy}
				{innerWidth}
				label={yourEps}
				labelAnchor="end"
				color="var(--series-2)"
				dashed
			/>
		{/if}
		{#if lambda !== null}
			<line class="level" x1="0" x2={innerWidth} y1={cut} y2={cut} />
		{/if}
	{/snippet}
</Chart>

<style>
	.bar {
		fill: color-mix(in srgb, var(--c) 55%, transparent);
		stroke: var(--c);
		stroke-width: 1;
	}
	.bar.root {
		fill: color-mix(in srgb, var(--ink-2) 22%, transparent);
		stroke: var(--ink-2);
	}
	.bar.kept {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.bar.dim {
		fill: color-mix(in srgb, var(--ink-2) 15%, transparent);
		stroke: var(--ink-2);
	}
	.level {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.stab {
		font-size: 11px;
		font-weight: 700;
		fill: var(--ink);
		paint-order: stroke;
		stroke: var(--surface-2);
		stroke-width: 3px;
	}
</style>
