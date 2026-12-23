<!-- Tile illustration: limes and lemons on either side of one straight line (the neuron's decision boundary); on hover the line swings into place. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const limes = [
		[44, 84],
		[62, 68],
		[78, 92],
		[56, 100],
		[96, 80],
		[74, 56],
		[108, 96]
	];
	const lemons = [
		[140, 44],
		[158, 28],
		[176, 50],
		[194, 26],
		[152, 64],
		[206, 46],
		[128, 30]
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<defs>
		<clipPath id="perceptron-art-clip"><rect x="12" y="8" width="216" height="104" /></clipPath>
	</defs>
	<g clip-path="url(#perceptron-art-clip)">
		<path class="soft c1" d="M0,-10H58L196,130H0Z" />
		<path class="soft c2" d="M58,-10H240V130H196Z" />
		<g class="swing">
			<line class="line c3" x1="58" y1="-10" x2="196" y2="130" />
		</g>
	</g>
	{#each limes as p, i (i)}
		<circle class="dot c1" cx={p[0]} cy={p[1]} r="4.5" />
	{/each}
	{#each lemons as p, i (i)}
		<rect class="dot c2" x={p[0] - 4.5} y={p[1] - 4.5} width="9" height="9" rx="1" />
	{/each}
</svg>

<style>
	.swing {
		transform-origin: 127px 60px;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .swing {
			animation: swing 0.9s cubic-bezier(0.34, 1.3, 0.64, 1) both;
		}
	}
	@keyframes swing {
		from {
			transform: rotate(40deg);
		}
	}
</style>
