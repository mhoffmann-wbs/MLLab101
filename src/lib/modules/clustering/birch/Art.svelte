<!-- Tile illustration: strikes gathered into three summaries (centre and radius); on hover the summary circles pop in one after another. -->
<script lang="ts">
	import { ART_H, ART_W } from '#lib/ui/art.ts';

	const groups = [
		{
			c: 'c1',
			cx: 62,
			cy: 46,
			r: 24,
			pts: [
				[50, 36],
				[72, 40],
				[58, 58],
				[76, 54],
				[48, 50]
			]
		},
		{
			c: 'c2',
			cx: 168,
			cy: 40,
			r: 18,
			pts: [
				[160, 32],
				[178, 36],
				[164, 50],
				[176, 48]
			]
		},
		{
			c: 'c3',
			cx: 120,
			cy: 80,
			r: 21,
			pts: [
				[108, 74],
				[132, 72],
				[114, 90],
				[134, 88],
				[122, 80]
			]
		}
	];
</script>

<svg class="art" viewBox="0 0 {ART_W} {ART_H}" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each groups as g, i (g.c)}
		<g class="pop" style="--i: {i * 5}">
			<circle class="soft {g.c}" cx={g.cx} cy={g.cy} r={g.r} />
			<circle class="line {g.c}" cx={g.cx} cy={g.cy} r={g.r} fill="none" />
		</g>
		{#each g.pts as [x, y], j (j)}
			<circle class="dot {g.c}" cx={x} cy={y} r="3.5" />
		{/each}
		<path class="cross" d="M{g.cx - 5},{g.cy}h10M{g.cx},{g.cy - 5}v10" />
	{/each}
</svg>

<style>
	.cross {
		stroke: var(--ink);
		stroke-width: 2;
	}
</style>
