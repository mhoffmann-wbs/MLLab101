<!-- Tile illustration: a new point, a ring around its three nearest neighbours; two of them are orange, so it is orange too. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const blue = [
		[38, 40],
		[54, 62],
		[34, 76],
		[62, 34]
	];
	const orange = [
		[168, 36],
		[196, 52],
		[182, 78],
		[154, 64]
	];
	const green = [
		[40, 98],
		[66, 92],
		[90, 99]
	];
	// The new point sits between blue and orange; its three nearest: blue, orange, orange.
	const q = { x: 122, y: 52 };
	const near = [
		[154, 64],
		[168, 36],
		[62, 34]
	];
	const r = 62.6;
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each blue as [x, y], i (i)}<circle class="dot c1" cx={x} cy={y} r="4.5" />{/each}
	{#each orange as [x, y], i (i)}<circle class="dot c2" cx={x} cy={y} r="4.5" />{/each}
	{#each green as [x, y], i (i)}<circle class="dot c3" cx={x} cy={y} r="4.5" />{/each}
	<g class="fade" style="--d: 0.15s">
		<circle class="guide" cx={q.x} cy={q.y} {r} />
		{#each near as [x, y], i (i)}
			<line class="line c1 thin" x1={q.x} y1={q.y} x2={x} y2={y} style="--c: var(--ink-2)" />
		{/each}
	</g>
	<circle class="dot c2 pop" cx={q.x} cy={q.y} r="7" />
</svg>

<style>
	.thin {
		stroke-width: 1.5;
	}
</style>
