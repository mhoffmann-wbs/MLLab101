<!-- Tile illustration: two stacks of dots (good, defective), a threshold line that slides into place and a 2×2 matrix. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const good = [28, 34, 40, 40, 46, 52, 52, 58, 64, 70, 76, 94];
	const bad = [58, 82, 96, 104, 112, 118, 124, 130, 138, 150, 160, 172];
	const stackRow = (xs: number[]) =>
		xs.map((x, i) => ({ x, r: xs.slice(0, i).filter((o) => Math.abs(o - x) < 8).length }));
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,100H224" />
	{#each stackRow(good) as p, i (i)}
		<circle class="dot c1" cx={p.x} cy={46 - p.r * 8} r="4" />
	{/each}
	{#each stackRow(bad) as p, i (i)}
		<circle class="dot c2" cx={p.x} cy={92 - p.r * 8} r="4" />
	{/each}
	<g class="slide">
		<rect class="soft c3" x="100" y="12" width="124" height="88" />
		<line class="line c3" x1="100" x2="100" y1="10" y2="100" />
	</g>
</svg>

<style>
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .slide {
			animation: slide 0.8s cubic-bezier(0.34, 1.3, 0.64, 1) both;
		}
	}
	@keyframes slide {
		from {
			transform: translateX(-46px);
		}
	}
</style>
