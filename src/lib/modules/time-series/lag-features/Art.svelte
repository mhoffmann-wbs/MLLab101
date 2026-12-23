<!-- Tile illustration: a series and its copies shifted by one and by seven steps (lags); on hover the copies slide into their shifted places. -->
<script lang="ts">
	import { ART_H, ART_W, polyline } from '#lib/ui/art.ts';

	const STEP = 4;
	const X0 = 24;
	const N = 40;
	const wave = (i: number) =>
		-8 * Math.sin((2 * Math.PI * i) / 7) - 0.12 * i + 2.5 * Math.sin(i * 2.3 + 1);
	const shape = (cy: number): [number, number][] =>
		Array.from({ length: N }, (_, i) => [X0 + i * STEP, cy + wave(i)]);
	const rows = [
		{ cy: 26, c: 'c1', dx: 0 },
		{ cy: 62, c: 'c3', dx: STEP },
		{ cy: 98, c: 'c2', dx: 7 * STEP }
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,6V112H224" />
	{#each rows as r, i (i)}
		<g class="copy" style="--dx: {r.dx}px">
			<path class="line {r.c}" d={polyline(shape(r.cy))} />
		</g>
	{/each}
	<path class="guide" d="M{X0 + 7 * STEP},10V108" />
</svg>

<style>
	.copy {
		transform: translateX(var(--dx));
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .copy {
			animation: slide 0.8s cubic-bezier(0.34, 1.2, 0.64, 1) both;
		}
	}
	@keyframes slide {
		from {
			transform: translateX(0);
		}
	}
</style>
