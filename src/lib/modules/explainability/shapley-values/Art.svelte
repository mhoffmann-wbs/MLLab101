<!-- Tile illustration: a waterfall from the base value to the prediction; the bars drop in one after another. -->
<script lang="ts">
	import { ART_W, ART_H } from '#lib/ui/art.ts';

	// [x start, width] of five steps; the first goes up, the second down, ...
	const bars = [
		{ x: 70, w: 44, y: 18 },
		{ x: 114, w: -22, y: 36 },
		{ x: 92, w: 52, y: 54 },
		{ x: 144, w: -14, y: 72 },
		{ x: 130, w: 26, y: 90 }
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,104H224" />
	<line class="guide c1" x1="70" x2="70" y1="10" y2="100" />
	<line class="guide c2" x1="156" x2="156" y1="10" y2="100" />
	{#each bars as b, i (i)}
		<rect
			class="fill grow-x"
			class:c3={b.w > 0}
			class:c2={b.w < 0}
			style="--i: {i}"
			x={Math.min(b.x, b.x + b.w)}
			y={b.y}
			width={Math.abs(b.w)}
			height="12"
			rx="2"
		/>
	{/each}
</svg>
