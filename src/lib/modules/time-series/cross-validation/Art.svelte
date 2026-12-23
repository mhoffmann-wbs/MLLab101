<!-- Tile illustration: a staircase of expanding training bars, each followed by its test block; on hover the folds grow one after another. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const rows = [0, 1, 2, 3].map((i) => ({ i, y: 18 + i * 21, train: 40 + i * 30 }));
	const x0 = 24;
	const test = 34;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each rows as r (r.i)}
		<rect
			class="fill c1 grow-x"
			style="--i: {r.i * 2}"
			x={x0}
			y={r.y}
			width={r.train}
			height="14"
			rx="2"
		/>
		<rect
			class="fill c2 fade"
			style="--d: {0.25 + r.i * 0.2}s"
			x={x0 + r.train + 2}
			y={r.y}
			width={test}
			height="14"
			rx="2"
		/>
	{/each}
</svg>
