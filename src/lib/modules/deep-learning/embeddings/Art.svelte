<!-- Tile illustration: a dozen scattered dots drift into three clusters on hover. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	// [scattered x, y, cluster x, y, colour]; three groups of four
	const centres = [
		[62, 40],
		[168, 38],
		[118, 88]
	];
	const scattered = [
		[34, 22],
		[84, 90],
		[196, 70],
		[128, 18],
		[26, 80],
		[150, 62],
		[210, 24],
		[98, 52],
		[60, 104],
		[184, 100],
		[116, 36],
		[18, 52]
	];
	const offsets = [
		[-9, -6],
		[8, -9],
		[-6, 8],
		[10, 6]
	];
	const dots = scattered.map(([x, y], i) => {
		const g = i % 3;
		const [dx, dy] = offsets[Math.floor(i / 3)];
		return { x, y, tx: centres[g][0] + dx - x, ty: centres[g][1] + dy - y, c: g + 1 };
	});
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	{#each dots as d, i (i)}
		<g class="move" style="--x1: {d.tx}px; --y1: {d.ty}px; --i: {i}">
			<circle class="dot c{d.c}" cx={d.x} cy={d.y} r="5" />
		</g>
	{/each}
</svg>
