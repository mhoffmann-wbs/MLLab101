<!-- Tile illustration: weekday and weekend dots with two bent curves at rest; on hover the curves draw themselves. -->
<script lang="ts">
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const work = (x: number) => 92 - 0.0042 * (x - 150) ** 2 + 24;
	const wend = (x: number) => 96 - 0.0072 * (x - 160) ** 2 + 6 + (x - 100) * -0.1;
	const xs = [34, 58, 80, 104, 128, 152, 176, 200];
	const nw = [6, -8, 7, -6, 8, -7, 6, -5];
	const ne = [-6, 7, -7, 8, -6, 6, -8, 5];
	const curve = (f: (x: number) => number) =>
		polyline(Array.from({ length: 42 }, (_, i) => [22 + i * 4.6, f(22 + i * 4.6)]));
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	<path class="line c1 draw" pathLength="1" style="--d: 0.1s" d={curve(work)} />
	<path class="line c2 dashed draw" pathLength="1" style="--d: 0.3s" d={curve(wend)} />
	{#each xs as x, i (i)}
		<circle class="dot c1" cx={x + 3} cy={work(x + 3) + nw[i]} r="4" />
		<rect class="dot c2" x={x - 4} y={wend(x) + ne[i] - 4} width="8" height="8" />
	{/each}
</svg>
