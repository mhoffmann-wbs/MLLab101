<script lang="ts">
	import type { ContinuousScale } from './types';

	export interface Interval {
		lo: number;
		hi: number;
		est: number;
		hit: boolean;
	}

	let {
		intervals,
		xScale,
		innerHeight,
		truth,
		truthLabel,
		color = 'var(--series-1)'
	}: {
		intervals: Interval[];
		xScale: ContinuousScale;
		innerHeight: number;
		/** Reference value drawn as a vertical line. */
		truth: number;
		truthLabel?: string;
		color?: string;
	} = $props();

	const step = $derived(innerHeight / Math.max(intervals.length, 1));
	const r = $derived(Math.max(1.5, Math.min(4, step / 3)));
	const tx = $derived(xScale(truth));
	const MISS = 'var(--critical)';
</script>

<line x1={tx} x2={tx} y1={0} y2={innerHeight} stroke="var(--ink-2)" stroke-dasharray="5 4" />
{#if truthLabel}<text x={tx + 6} y={12} class="label">{truthLabel}</text>{/if}
{#each intervals as d, i (i)}
	{@const y = (i + 0.5) * step}
	{@const c = d.hit ? color : MISS}
	<line x1={xScale(d.lo)} x2={xScale(d.hi)} y1={y} y2={y} stroke={c} stroke-width={1.5} />
	{#if d.hit}
		<circle cx={xScale(d.est)} cy={y} {r} fill={c} />
	{:else}
		<circle cx={xScale(d.est)} cy={y} {r} fill="var(--surface)" stroke={c} stroke-width={1.5} />
	{/if}
{/each}

<style>
	.label {
		font-size: 12px;
		fill: var(--ink-2);
	}
</style>
