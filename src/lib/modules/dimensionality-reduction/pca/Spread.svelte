<script lang="ts">
	import { scaleLinear } from 'd3';
	import Chart from '#lib/viz/Chart.svelte';

	export interface Strip {
		/** Heading, e.g. "Along your axis (30°)". */
		title: string;
		/** Value text on the right, e.g. "52.3 cm² · 78 %". */
		value: string;
		/** Coordinates of every point along the axis, relative to the mean. */
		coords: number[];
		variance: number;
		color: string;
		/** Accessible description of the strip. */
		label: string;
	}

	let {
		strips,
		radius,
		note,
		active,
		onfocus
	}: {
		strips: Strip[];
		/** Half-width of the shared scale, so that spreads are comparable between strips and angles. */
		radius: number;
		note: string;
		/** Index of the strip whose axis the scatter currently projects onto. */
		active: number;
		/** Hover or keyboard focus on a strip: project onto its axis; leaving goes back to 0. */
		onfocus: (k: 0 | 1) => void;
	} = $props();
</script>

<div class="spread">
	{#each strips as s, k (k)}
		<div
			class="strip"
			class:active={active === k}
			role="group"
			aria-label={s.title}
			onpointerenter={() => onfocus(k as 0 | 1)}
			onpointerleave={() => onfocus(0)}
		>
			<div class="head">
				<span class="title">{s.title}</span>
				<span class="value tabular">{s.value}</span>
			</div>
			<Chart label={s.label} height={40} margin={{ top: 6, right: 10, bottom: 6, left: 10 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([-radius, radius]).range([0, innerWidth])}
					{@const sd = Math.sqrt(s.variance)}
					{@const mid = innerHeight / 2}
					<rect
						class="band"
						x={x(-sd)}
						y={mid - 9}
						width={x(sd) - x(-sd)}
						height={18}
						style:fill={s.color}
					/>
					<line class="base" x1={0} x2={innerWidth} y1={mid} y2={mid} />
					<line class="zero" x1={x(0)} x2={x(0)} y1={mid - 11} y2={mid + 11} />
					{#each s.coords as c, i (i)}
						<circle
							class="dot"
							cx={x(c)}
							cy={mid + ((i % 5) - 2) * 2.5}
							r="4"
							style:fill={s.color}
						/>
					{/each}
				{/snippet}
			</Chart>
		</div>
	{/each}
	<p class="note">{note}</p>
</div>

<style>
	.spread {
		display: grid;
		gap: 0.1rem;
		margin-top: 0.5rem;
	}
	.strip {
		border-radius: 6px;
		padding: 0 0.3rem;
		border: 1px solid transparent;
	}
	.strip.active {
		border-color: var(--border);
		background: var(--surface-2);
	}
	.head {
		display: flex;
		justify-content: space-between;
		gap: 0.75rem;
		font-size: 0.85rem;
		margin-top: 0.3rem;
	}
	.title {
		color: var(--ink-2);
	}
	.value {
		font-weight: 700;
		color: var(--ink);
	}
	.band {
		opacity: 0.14;
	}
	.base {
		stroke: var(--axis);
		stroke-width: 1;
	}
	.zero {
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.dot {
		fill-opacity: 0.55;
		stroke: var(--surface);
		stroke-width: 0.75;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0.3rem 0 0;
	}
</style>
