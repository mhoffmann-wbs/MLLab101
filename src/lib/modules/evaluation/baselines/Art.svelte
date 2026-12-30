<!-- Tile illustration: rising dots, a flat baseline through their mean, and the fitted line that has to beat it. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const xs = [34, 54, 72, 96, 118, 140, 160, 182, 204];
	const noise = [10, -12, 6, -4, 14, -10, 8, -9, 6];
	const fit = (x: number) => 92 - 0.32 * (x - 20);
	const pts = xs.map((x, i) => ({ x, y: fit(x) + noise[i] }));
	const mean = pts.reduce((s, p) => s + p.y, 0) / pts.length;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each pts as p, i (i)}
		<line class="line c2 sticks" x1={p.x} x2={p.x} y1={p.y} y2={mean} />
	{/each}
	<line class="line c2" x1="22" x2="218" y1={mean} y2={mean} />
	<path class="line c7 draw" pathLength="1" style="--d: 0.15s" d="M22,{fit(22)}L218,{fit(218)}" />
	{#each pts as p, i (i)}
		<circle class="dot c1" cx={p.x} cy={p.y} r="4" />
	{/each}
</svg>

<style>
	.sticks {
		stroke-width: 1.5;
		opacity: 0.5;
	}
</style>
