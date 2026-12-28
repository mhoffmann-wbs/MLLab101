<!-- A 14×14 greyscale digit (values 0–1, dark = ink) as crisp square cells. -->
<script lang="ts">
	import { DIGIT_SIDE } from '#lib/data/digits.ts';

	let {
		values,
		label,
		size = '100%'
	}: {
		values: readonly number[];
		/** Accessible description. */
		label: string;
		size?: string;
	} = $props();

	const shade = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 100);
</script>

<svg
	class="digit"
	viewBox="0 0 {DIGIT_SIDE} {DIGIT_SIDE}"
	width={size}
	role="img"
	aria-label={label}
	shape-rendering="crispEdges"
>
	{#each values as v, i (i)}
		<rect
			x={i % DIGIT_SIDE}
			y={Math.floor(i / DIGIT_SIDE)}
			width="1"
			height="1"
			fill="color-mix(in srgb, var(--ink) {shade(v)}%, var(--surface))"
		/>
	{/each}
</svg>

<style>
	.digit {
		display: block;
		aspect-ratio: 1;
		height: auto;
		border: 1px solid var(--axis);
	}
</style>
