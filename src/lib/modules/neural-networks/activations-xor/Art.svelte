<!-- Tile illustration: the four XOR points and the band between two lines that holds the "on" points; on hover the two lines slide apart from one. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<defs>
		<clipPath id="xor-art-clip"><rect x="64" y="6" width="112" height="108" rx="4" /></clipPath>
	</defs>
	<rect class="frame" x="64" y="6" width="112" height="108" rx="4" />
	<g clip-path="url(#xor-art-clip)">
		<g transform="rotate(45 120 60)">
			<rect class="soft c2 band" x="20" y="34" width="200" height="52" />
			<g class="up"><line class="line c7" x1="20" y1="34" x2="220" y2="34" /></g>
			<g class="down"><line class="line c5" x1="20" y1="86" x2="220" y2="86" /></g>
		</g>
	</g>
	<circle class="dot c1" cx="86" cy="94" r="5.5" />
	<circle class="dot c1" cx="154" cy="26" r="5.5" />
	<rect class="sq fill c2" x="80.5" y="20.5" width="11" height="11" />
	<rect class="sq fill c2" x="148.5" y="88.5" width="11" height="11" />
</svg>

<style>
	.frame {
		fill: none;
		stroke: var(--axis);
		stroke-width: 1.5;
	}
	.sq {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.band {
		transform-origin: 120px 60px;
	}
	@media (prefers-reduced-motion: no-preference) {
		:global(.tile:is(:hover, :focus-visible)) .up {
			animation: up 0.8s ease-in-out both;
		}
		:global(.tile:is(:hover, :focus-visible)) .down {
			animation: down 0.8s ease-in-out both;
		}
		:global(.tile:is(:hover, :focus-visible)) .band {
			animation: grow 0.8s ease-in-out both;
		}
	}
	@keyframes up {
		from {
			transform: translateY(26px);
		}
	}
	@keyframes down {
		from {
			transform: translateY(-26px);
		}
	}
	@keyframes grow {
		from {
			transform: scaleY(0.02);
		}
	}
</style>
