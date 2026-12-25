<!-- Tile illustration: dots squeezed together at the middle of a sigmoid curve spread out over it on hover. -->
<script lang="ts">
	import { ART_H, ART_W, BASE, polyline } from '#lib/ui/art.ts';

	const sig = (z: number) => 1 / (1 + Math.exp(-z));
	// x in [-6, 6] maps to 24..216 px; the curve runs from BASE down to 18 px
	const px = (z: number) => 120 + z * 16;
	const py = (z: number) => BASE - 82 * sig(z);
	const curve = polyline(
		Array.from({ length: 49 }, (_, i) => [px(-6 + i * 0.25), py(-6 + i * 0.25)])
	);
	// eleven values: squeezed together at rest (--x0, --y0), spread out on hover
	const zs = Array.from({ length: 11 }, (_, i) => (i - 5) * 0.55);
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<line class="axis" x1="24" x2="216" y1={BASE + 8} y2={BASE + 8} />
	<path class="line c2" d={curve} />
	{#each zs as z, i (i)}
		<g class="move" style="--x0: {px(z / 12) - px(z)}px; --i: {i}">
			<circle class="dot c1" cx={px(z)} cy={BASE + 8} r="3.5" />
		</g>
		<g class="move" style="--x0: {px(z / 12) - px(z)}px; --y0: {py(z / 12) - py(z)}px; --i: {i}">
			<circle class="dot c3" cx={px(z)} cy={py(z)} r="3.5" />
		</g>
	{/each}
</svg>
