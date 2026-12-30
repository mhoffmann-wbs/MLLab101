<!-- Tile illustration: two classes on either side of a diagonal; a tree's staircase follows it
	roughly, the built column A − B cuts it in one straight line, which draws itself on hover. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	// Points above the line y = x − 20 (in tile coordinates: up is smaller y) belong to class 2
	const pts: [number, number][] = [
		[40, 30],
		[62, 48],
		[56, 22],
		[88, 38],
		[104, 60],
		[120, 30],
		[140, 52],
		[160, 40],
		[70, 88],
		[100, 92],
		[128, 84],
		[150, 96],
		[176, 74],
		[196, 64],
		[190, 92],
		[210, 50]
	];
	const above = ([x, y]: [number, number]) => y < 140 - x * 0.6;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	<path class="guide" d="M24,112V92H70V76H112V62H150V44H186V30H222" />
	{#each pts as p, i (i)}
		<circle class="dot {above(p) ? 'c1' : 'c2'}" cx={p[0]} cy={p[1]} r="4.5" />
	{/each}
	<path class="line c3 draw" pathLength="1" style="--d: 0.15s" d="M20,128L226,4" />
</svg>
