<!-- Tile illustration: a small dendrogram over five points; its links grow upward on hover. -->
<script lang="ts">
	const leaves = [40, 80, 120, 160, 200];
	const base = 100;
	// Each merge: x of the two children, their heights (y) and the height of the join.
	const merges = [
		{ l: 40, r: 80, yl: base, yr: base, top: 72, cx: 60 },
		{ l: 160, r: 200, yl: base, yr: base, top: 62, cx: 180 },
		{ l: 120, r: 180, yl: base, yr: 62, top: 42, cx: 150 },
		{ l: 60, r: 150, yl: 72, yr: 42, top: 18, cx: 105 }
	];
	const link = (m: (typeof merges)[number]) => `M${m.l},${m.yl}V${m.top}H${m.r}V${m.yr}`;
</script>

<svg class="art" viewBox="0 0 240 120" aria-hidden="true" focusable="false">
	<path class="axis" d="M16,8V108H224" />
	{#each merges as m, i (i)}
		<path class="line c1 draw" style="--d: {0.1 + i * 0.25}s" pathLength="1" d={link(m)} />
	{/each}
	<line class="guide" x1="22" x2="218" y1="52" y2="52" />
	{#each leaves as x, i (i)}
		<circle class="dot c2" cx={x} cy={base} r="4.5" />
	{/each}
</svg>
