<!-- Tile illustration: accuracy bars on past and on live data; the leaky column is perfect on the past and collapses live. On hover the bars grow in. -->
<script lang="ts">
	import { BASE } from '#lib/ui/art.ts';

	const bars = [
		{ x: 40, h: 62, c: 'c1', i: 0 },
		{ x: 68, h: 60, c: 'c1', i: 1 },
		{ x: 124, h: 78, c: 'c2', i: 2 },
		{ x: 152, h: 28, c: 'bad', i: 3 }
	];
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<path class="axis" d="M20,10V{BASE}H224" />
	<path class="guide" d="M24,{BASE - 34}H220" />
	{#each bars as b (b.x)}
		<rect
			class="fill grow {b.c}"
			style="--i: {b.i}"
			x={b.x}
			y={BASE - b.h}
			width="22"
			height={b.h}
			rx="3"
		/>
	{/each}
	<path style="--d: 0.5s" d="M170,{BASE - 40}L186,{BASE - 12}M186,{BASE - 40}L170,{BASE - 12}" />
</svg>
