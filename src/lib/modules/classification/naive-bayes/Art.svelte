<!-- Tile illustration: per-word probability bars (orange = spam, blue = not spam) multiply into a verdict bar pair. -->
<script lang="ts">
	import { ART_H, ART_W, BASE } from '#lib/ui/art.ts';

	// [spam height, not-spam height] for three words.
	const words = [
		[56, 22],
		[40, 30],
		[62, 18]
	];
	const bw = 13;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M12,{BASE}H228" />
	{#each words as [s, h], i (i)}
		{@const x = 22 + i * 48}
		<rect class="fill c2 grow" style="--i: {i}" {x} y={BASE - s} width={bw} height={s} rx="2" />
		<rect
			class="fill c1 grow"
			style="--i: {i}"
			x={x + bw + 3}
			y={BASE - h}
			width={bw}
			height={h}
			rx="2"
		/>
		{#if i < 2}<text class="label" x={x + 2 * bw + 11} y={BASE - 20} text-anchor="middle">×</text
			>{/if}
	{/each}
	<text class="label" x="158" y={BASE - 20} text-anchor="middle">=</text>
	<rect class="fill c2 grow" style="--i: 4" x="176" y={BASE - 86} width="20" height="86" rx="2" />
	<rect class="fill c1 grow" style="--i: 4" x="200" y={BASE - 12} width="20" height="12" rx="2" />
</svg>
