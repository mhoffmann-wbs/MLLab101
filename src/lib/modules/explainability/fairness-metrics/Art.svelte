<!-- Tile illustration: score dots of two groups (repaid / defaulted) with one threshold each; the two lines slide together on hover. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const a = [60, 76, 94, 108, 120, 132, 144, 156, 170, 182];
	const b = [36, 52, 66, 80, 92, 104, 118, 130, 150, 164];
	const aBad = [40, 66, 90, 112];
	const bBad = [44, 58, 76, 96, 110, 124, 140];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,104H224" />
	<path class="guide" d="M16,56H224" />
	{#each a as x, i (i)}
		<circle class="dot c1" cx={x + 14} cy={18 + (i % 3) * 8} r="4" />
	{/each}
	{#each aBad as x, i (i)}
		<circle class="dot c2" cx={x + 14} cy={34 + (i % 2) * 8} r="4" />
	{/each}
	{#each b as x, i (i)}
		<circle class="dot c1" cx={x + 14} cy={66 + (i % 3) * 8} r="4" />
	{/each}
	{#each bBad as x, i (i)}
		<circle class="dot c2" cx={x + 14} cy={86 + (i % 2) * 8} r="4" />
	{/each}
	<line class="line c3" x1="130" x2="130" y1="8" y2="52" />
	<line class="line c3 move" style="--x0: 0px; --x1: 22px" x1="108" x2="108" y1="60" y2="104" />
</svg>
