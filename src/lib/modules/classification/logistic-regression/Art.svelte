<!-- Tile illustration: two overlapping point clouds, probability shading and a boundary that swings into place. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const a = [
		[40, 80],
		[58, 66],
		[74, 86],
		[52, 96],
		[92, 74],
		[70, 58],
		[104, 92],
		[104, 60]
	];
	const b = [
		[134, 48],
		[152, 32],
		[170, 52],
		[188, 28],
		[148, 62],
		[200, 46],
		[120, 36],
		[116, 76]
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<defs>
		<clipPath id="logreg-art-clip"><rect x="12" y="8" width="216" height="104" /></clipPath>
	</defs>
	<g clip-path="url(#logreg-art-clip)">
		<path class="soft c1" d="M0,-10H55.9L200.4,130H0Z" />
		<path class="soft c2" d="M55.9,-10H240V130H200.4Z" />
		<g class="swing">
			<line class="line c3" x1="60" y1="-6" x2="196" y2="126" />
		</g>
	</g>
	{#each a as p, i (i)}
		<circle class="dot c1" cx={p[0]} cy={p[1]} r="4.5" />
	{/each}
	{#each b as p, i (i)}
		<circle class="dot c2" cx={p[0]} cy={p[1]} r="4.5" />
	{/each}
	<circle class="ink" style="fill: none" cx="116" cy="76" r="8" />
</svg>

<style>
	.swing {
		transform-origin: 128px 60px;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .swing {
			animation: swing 0.9s cubic-bezier(0.34, 1.3, 0.64, 1) both;
		}
	}
	@keyframes swing {
		from {
			transform: rotate(-35deg);
		}
	}
</style>
