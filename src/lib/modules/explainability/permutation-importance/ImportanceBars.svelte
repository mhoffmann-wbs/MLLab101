<!-- Horizontal importance bars, sorted by the caller. Optional dots (one per repeat) and a whisker mean ± std. -->
<script lang="ts">
	import { scaleLinear } from 'd3';

	export interface BarRow {
		label: string;
		value: number;
		/** One value per repeat, drawn as dots. */
		values?: number[];
		/** Whisker half-width around `value`. */
		std?: number;
		/** Highlight the row's label. */
		mark?: boolean;
	}

	let {
		rows,
		color,
		format,
		title,
		domain
	}: {
		rows: BarRow[];
		color: string;
		format: (v: number) => string;
		title: string;
		/** Shared x domain [min, max]; defaults to the data. */
		domain?: [number, number];
	} = $props();

	const ROW = 30;
	const TOP = 4;
	const LABEL_W = 150;
	const VALUE_W = 48;

	let width = $state(0);
	const height = $derived(TOP + rows.length * ROW + 22);
	const lo = $derived(
		domain
			? domain[0]
			: Math.min(0, ...rows.flatMap((r) => [r.value - (r.std ?? 0), ...(r.values ?? [])]))
	);
	const hi = $derived(
		domain
			? domain[1]
			: Math.max(
					0.001,
					...rows.flatMap((r) => [r.value + (r.std ?? 0), ...(r.values ?? []), r.value])
				)
	);
	const x = $derived(scaleLinear([lo, hi], [LABEL_W, Math.max(LABEL_W + 40, width - VALUE_W - 6)]));
	const ticks = $derived(x.ticks(5));
</script>

<figure>
	<figcaption>{title}</figcaption>
	<div bind:clientWidth={width}>
		{#if width > 0}
			<svg {width} {height} role="img" aria-label={title}>
				{#each ticks as tk (tk)}
					<line class="grid" x1={x(tk)} x2={x(tk)} y1={TOP} y2={TOP + rows.length * ROW} />
					<text class="tick" x={x(tk)} y={TOP + rows.length * ROW + 15} text-anchor="middle"
						>{format(tk)}</text
					>
				{/each}
				<line class="zero" x1={x(0)} x2={x(0)} y1={TOP} y2={TOP + rows.length * ROW} />
				{#each rows as r, i (r.label)}
					{@const cy = TOP + i * ROW + ROW / 2}
					<text class="lab" class:mark={r.mark} x={LABEL_W - 8} y={cy + 4} text-anchor="end"
						>{i + 1}. {r.label}</text
					>
					<rect
						class="bar"
						x={Math.min(x(0), x(r.value))}
						y={cy - 8}
						width={Math.abs(x(r.value) - x(0))}
						height="16"
						rx="2"
						fill={color}
					/>
					{#if r.std !== undefined}
						<g class="whisker">
							<line x1={x(r.value - r.std)} x2={x(r.value + r.std)} y1={cy} y2={cy} />
							<line x1={x(r.value - r.std)} x2={x(r.value - r.std)} y1={cy - 5} y2={cy + 5} />
							<line x1={x(r.value + r.std)} x2={x(r.value + r.std)} y1={cy - 5} y2={cy + 5} />
						</g>
					{/if}
					{#each r.values ?? [] as v, k (k)}
						<circle class="dot" cx={x(v)} cy={cy + ((k % 5) - 2) * 2.2} r="2.2" />
					{/each}
					<text class="val tabular" x={width - VALUE_W + 8} y={cy + 4}>{format(r.value)}</text>
				{/each}
			</svg>
		{/if}
	</div>
</figure>

<style>
	figure {
		margin: 0;
	}
	figcaption {
		font-size: 0.9rem;
		font-weight: 600;
		color: var(--ink);
		margin-bottom: 0.25rem;
	}
	svg {
		display: block;
		overflow: visible;
	}
	.grid {
		stroke: var(--axis);
		stroke-width: 1;
		stroke-dasharray: 2 4;
		opacity: 0.6;
	}
	.zero {
		stroke: var(--ink-2);
		stroke-width: 1;
	}
	.tick {
		font-size: 11px;
		fill: var(--ink-2);
	}
	.lab {
		font-size: 13px;
		fill: var(--ink);
	}
	.lab.mark {
		font-weight: 700;
	}
	.val {
		font-size: 12px;
		fill: var(--ink-2);
	}
	.whisker line {
		stroke: var(--ink);
		stroke-width: 1.4;
	}
	.dot {
		fill: var(--surface);
		stroke: var(--ink);
		stroke-width: 0.8;
		opacity: 0.85;
	}
</style>
