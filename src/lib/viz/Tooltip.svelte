<script lang="ts">
	let {
		x,
		y,
		lines,
		innerWidth
	}: {
		x: number;
		y: number;
		lines: string[];
		innerWidth: number;
	} = $props();

	const LINE_H = 15;
	const PAD = 8;
	const OFFSET = 10;

	const w = $derived(Math.max(...lines.map((l) => l.length), 1) * 7 + 2 * PAD);
	const h = $derived(lines.length * LINE_H + 2 * PAD - 2);
	// Flip to the left of the anchor when the box would overflow; clamp at the top.
	const left = $derived(x + OFFSET + w > innerWidth ? x - OFFSET - w : x + OFFSET);
	const top = $derived(Math.max(y - h - 6, 0));
</script>

<g transform="translate({left},{top})" pointer-events="none">
	<rect width={w} height={h} rx={6} />
	{#each lines as l, i (i)}
		<text x={PAD} y={PAD + 8 + i * LINE_H}>{l}</text>
	{/each}
</g>

<style>
	rect {
		fill: var(--surface);
		stroke: var(--border);
	}
	text {
		font-size: 12px;
		fill: var(--ink);
	}
</style>
