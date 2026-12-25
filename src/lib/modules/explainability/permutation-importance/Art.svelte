<!-- Tile illustration: horizontal importance bars with spread whiskers; the bars grow one after another on hover. -->
<script lang="ts">
	const bars = [
		{ w: 140, s: 14 },
		{ w: 104, s: 18 },
		{ w: 72, s: 12 },
		{ w: 40, s: 10 },
		{ w: 6, s: 12 }
	];
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<path class="axis" d="M60,10V100" />
	{#each bars as b, i (i)}
		<g class="grow-x" style="--i: {i}">
			<rect class="fill c2" x="60" y={16 + i * 17} width={b.w} height="10" rx="2" />
		</g>
		<g>
			<path class="line c3" d="M{60 + b.w - b.s},{21 + i * 17}H{60 + b.w + b.s}" />
			<path class="line c3" d="M{60 + b.w - b.s},{17 + i * 17}V{25 + i * 17}" />
			<path class="line c3" d="M{60 + b.w + b.s},{17 + i * 17}V{25 + i * 17}" />
		</g>
		<rect class="fill c1" x="22" y={18 + i * 17} width="26" height="6" rx="3" />
	{/each}
</svg>
