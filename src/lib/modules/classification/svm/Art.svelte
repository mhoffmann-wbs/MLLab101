<!-- Tile illustration: two point clouds, the widest street between them with its support vectors; the street widens on hover. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const a = [
		[36, 40],
		[56, 28],
		[70, 50],
		[48, 62],
		[94, 24],
		[116, 58],
		[64, 78],
		[30, 74],
		[100, 86]
	];
	const b = [
		[162, 80],
		[156, 40],
		[192, 62],
		[206, 88],
		[190, 100],
		[218, 74],
		[184, 36]
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<defs>
		<clipPath id="svm-art-clip"><rect x="12" y="8" width="216" height="104" /></clipPath>
	</defs>
	<g clip-path="url(#svm-art-clip)">
		<g class="street">
			<path class="soft c3" d="M72,-10L102,-10L194,130L164,130Z" />
			<line class="line c3 dashed" x1="72" y1="-10" x2="164" y2="130" />
			<line class="line c3 dashed" x1="102" y1="-10" x2="194" y2="130" />
		</g>
		<line class="line c3" x1="87" y1="-10" x2="179" y2="130" />
	</g>
	{#each a as p, i (i)}
		<circle class="dot c1" cx={p[0]} cy={p[1]} r="4.5" />
	{/each}
	{#each b as p, i (i)}
		<rect class="dot c2" x={p[0] - 4} y={p[1] - 4} width="8" height="8" />
	{/each}
	<circle class="ink c3" cx="94" cy="24" r="8" />
	<circle class="ink c3" cx="116" cy="58" r="8" />
	<circle class="ink c3" cx="162" cy="80" r="8" />
</svg>

<style>
	.street {
		transform-origin: 133px 60px;
	}
	.ink {
		fill: none;
		stroke: var(--c);
		stroke-width: 1.8;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .street {
			animation: widen 0.9s cubic-bezier(0.34, 1.3, 0.64, 1) both;
		}
	}
	@keyframes widen {
		from {
			transform: scaleX(0.4);
		}
	}
</style>
