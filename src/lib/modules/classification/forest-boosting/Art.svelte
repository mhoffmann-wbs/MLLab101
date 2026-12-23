<!-- Tile illustration: dots in two classes over stepwise shading built by three stumps; the stumps' lines draw one by one on hover. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const a: [number, number][] = [
		[34, 36],
		[54, 74],
		[70, 28],
		[48, 94],
		[88, 58],
		[100, 84],
		[78, 98]
	];
	const b: [number, number][] = [
		[146, 30],
		[170, 64],
		[198, 36],
		[212, 80],
		[160, 92],
		[134, 70],
		[190, 100]
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<rect class="soft c1" x="12" y="8" width="72" height="104" />
	<rect class="soft c1" x="84" y="8" width="40" height="104" opacity="0.5" />
	<rect class="soft c2" x="124" y="8" width="52" height="104" opacity="0.5" />
	<rect class="soft c2" x="176" y="8" width="52" height="104" />
	<path class="line c3 draw" style="--d: 0.1s" pathLength="1" d="M84,8V112" />
	<path class="line c3 draw" style="--d: 0.35s" pathLength="1" d="M124,8V112" />
	<path class="line c3 draw" style="--d: 0.6s" pathLength="1" d="M176,8V112" />
	{#each a as p, i (i)}
		<circle class="dot pop c1" style="--i: {i}" cx={p[0]} cy={p[1]} r="4.5" />
	{/each}
	{#each b as p, i (i)}
		<circle class="dot pop c2" style="--i: {i}" cx={p[0]} cy={p[1]} r="4.5" />
	{/each}
	<circle class="ink" style="fill: none" cx="134" cy="70" r="8" />
	<circle class="ink" style="fill: none" cx="100" cy="84" r="8" />
</svg>
