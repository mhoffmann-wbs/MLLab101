<!-- Tile illustration: a scatter split by two axis-aligned lines into three tinted regions; the second split appears on hover. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	// Plot area 20…228 × 10…100; first split at x = 100, second (right half only) at y = 55; on hover the lines draw and the regions fade in.
	const dots: [number, number, 1 | 2 | 3][] = [
		[40, 30, 1],
		[58, 52, 1],
		[72, 24, 1],
		[84, 70, 1],
		[50, 78, 1],
		[30, 62, 1],
		[124, 80, 2],
		[150, 88, 2],
		[186, 74, 2],
		[208, 86, 2],
		[170, 66, 2],
		[130, 40, 3],
		[158, 22, 3],
		[190, 34, 3],
		[214, 18, 3],
		[176, 46, 3]
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M20,10V100H228" />
	<rect class="soft c1" x="20" y="10" width="80" height="90" />
	<rect class="soft c2" x="100" y="55" width="128" height="45" />
	<rect class="soft c3 fade" style="--d: 0.5s" x="100" y="10" width="128" height="45" />
	<path class="line draw" style="--d: 0.1s; --c: var(--ink-2)" pathLength="1" d="M100,10V100" />
	<path class="line draw" style="--d: 0.45s; --c: var(--ink-2)" pathLength="1" d="M100,55H228" />
	{#each dots as [x, y, k], i (i)}
		<circle class="dot pop c{k}" style="--i: {i}" cx={x} cy={y} r="4.5" />
	{/each}
</svg>
