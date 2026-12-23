<!-- Tile illustration: noisy points with a smooth line and fading weight bars; on hover the line catches up with the points from a flat start. -->
<script lang="ts">
	import { ART_H, ART_W, BASE, polyline } from '#lib/ui/art.ts';

	const xs = Array.from({ length: 12 }, (_, i) => 24 + i * 15);
	const base = (i: number) => 74 - i * 2.2 + 12 * Math.sin(i / 1.6);
	const noise = [4, -7, 6, -3, 8, -6, 3, -5, 7, -4, 5, -2];
	const ys = xs.map((_, i) => base(i) + noise[i]);
	const smooth = xs.map((_, i) => base(i));
	const line = polyline(xs.map((x, i) => [x, smooth[i]]));
	const bars = Array.from({ length: 6 }, (_, k) => ({ x: 148 + k * 12, h: 26 * 0.6 ** k }));
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each bars as b, k (k)}
		<rect class="soft c3 grow" style="--i: {k}" x={b.x} y={BASE - b.h} width="9" height={b.h} />
	{/each}
	<g class="catch">
		<path class="line c2" d={line} pathLength="1" />
	</g>
	{#each xs as x, i (i)}
		<circle class="dot c1" cx={x} cy={ys[i]} r="3.5" />
	{/each}
</svg>

<style>
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .catch {
			animation: catch-up 1.1s ease-out both;
		}
	}
	@keyframes catch-up {
		from {
			transform: translateY(26px) scaleY(0.2);
			opacity: 0.3;
		}
	}
	.catch {
		transform-origin: 0 74px;
	}
</style>
