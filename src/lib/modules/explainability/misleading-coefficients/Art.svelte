<!-- Tile illustration: coefficient bars around a zero line, one almost invisible, and a pair of linked dots (the correlated twin); the bars grow on hover. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	// [width in px, direction]: income, debt ratio, years in job, application number
	const bars: [number, number][] = [
		[84, 1],
		[60, -1],
		[44, 1],
		[3, -1]
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#each bars as [w, dir], i (i)}
		<rect
			class="fill c2 grow-x"
			style="--i: {i}"
			x={dir > 0 ? 100 : 100 - w}
			y={16 + i * 22}
			width={w}
			height="14"
			rx="2"
		/>
	{/each}
	<path class="axis" d="M100,8V104" />
	<g>
		<path class="line c3" d="M196,40L214,74" />
		<circle class="dot c3 pop" style="--i: 6" cx="196" cy="40" r="5" />
		<circle class="dot c3 pop" style="--i: 8" cx="214" cy="74" r="5" />
	</g>
</svg>
