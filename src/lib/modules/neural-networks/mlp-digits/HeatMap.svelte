<!--
	A 14×14 picture of 196 signed numbers (one per pixel): positive values in series-1 (blue), negative in series-2
	(orange), opacity proportional to |value| / max. Every cell has a tooltip with its sign and value,
	so the sign never relies on colour alone.
-->
<script lang="ts">
	import { DIGIT_SIDE as N } from '#lib/data/digits.ts';

	let {
		values,
		max,
		size = 64,
		describe
	}: {
		values: readonly number[];
		/** The value that gets full opacity. */
		max: number;
		size?: number;
		/** Tooltip text of one cell. */
		describe: (row: number, col: number, v: number) => string;
	} = $props();
</script>

<svg width={size} height={size} viewBox="0 0 {N} {N}" role="img" aria-hidden="true" class="map">
	{#each values as v, i (i)}
		<rect
			x={i % N}
			y={Math.floor(i / N)}
			width="1.02"
			height="1.02"
			fill={v >= 0 ? 'var(--series-1)' : 'var(--series-2)'}
			fill-opacity={max > 0 ? Math.min(1, Math.abs(v) / max) : 0}
		>
			<title>{describe(Math.floor(i / N) + 1, (i % N) + 1, v)}</title>
		</rect>
	{/each}
	<rect class="frame" x="0" y="0" width={N} height={N} />
</svg>

<style>
	.map {
		display: block;
		background: var(--surface);
	}
	.frame {
		fill: none;
		stroke: var(--axis);
		stroke-width: 0.14;
	}
</style>
