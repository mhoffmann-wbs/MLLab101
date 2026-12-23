<!-- Tile illustration: training error falls with every column, cross-validation error turns back up; on hover the two curves draw themselves. -->
<script lang="ts">
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const X0 = 30;
	const DX = 20;
	const idx = [0, 1, 2, 3, 4, 5, 6, 7, 8];
	// Heights are errors: y = 100 - error
	const train: [number, number][] = idx.map((i) => [X0 + i * DX, 94 - 54 * Math.exp(-i * 0.5)]);
	const cv: [number, number][] = idx.map((i) => [
		X0 + i * DX,
		86 - 62 * Math.exp(-i * 0.65) - 3 * Math.max(0, i - 4) ** 2
	]);
	const best = cv.reduce((b, p, i) => (p[1] > cv[b][1] ? i : b), 0);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M18,8V100H226" />
	<path class="line c1 draw" d={polyline(train)} pathLength="1" style="--d: 0s" />
	<path class="line c2 draw" d={polyline(cv)} pathLength="1" style="--d: 0.25s" />
	{#each cv as p, i (i)}
		<circle class="dot c2 fade" cx={p[0]} cy={p[1]} r="2.6" style="--d: {0.4 + i * 0.05}s" />
	{/each}
	<circle class="ink c2 pop" style="--i: 0" cx={cv[best][0]} cy={cv[best][1]} r="6.5" />
	<path class="guide" d="M{cv[best][0]},{cv[best][1] + 8}V100" />
</svg>
