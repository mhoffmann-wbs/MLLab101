<!--
	The CF tree as boxes: one row of entry cells per node, each cell showing its N. Leaf entries take
	the colour of their circle on the map; a line joins an inner entry to the node below it. The path
	the current point took is outlined and the entry that holds it is marked.
-->
<script lang="ts">
	import type { SnapNode } from '#lib/ml/birch.ts';

	let {
		tree,
		entryColor,
		path = [],
		entry = -1,
		label
	}: {
		tree: SnapNode;
		/** Colour of a leaf entry (by id), given the id of its leaf. */
		entryColor: (entryId: number, leafId: number) => string;
		/** Node ids the current point passed on its way down. */
		path?: number[];
		/** Id of the leaf entry that took the current point. */
		entry?: number;
		label: string;
	} = $props();

	const CELL = 30;
	const H = 22;
	const PAD = 3;
	const GAP = 10;
	const LEVEL = 46;

	interface Box {
		node: SnapNode;
		x: number;
		y: number;
		w: number;
		/** Inner entries: where each child's box starts. */
		links: { from: number; to: { x: number; y: number } }[];
	}

	const layout = $derived.by(() => {
		const boxes: Box[] = [];
		let cursor = 0;
		const widthOf = (n: SnapNode) => n.entries.length * CELL + 2 * PAD;
		// lays out the subtree, returns its box; leaves go left to right, parents centre above
		const place = (node: SnapNode, depth: number): Box => {
			const w = widthOf(node);
			const y = depth * LEVEL;
			if (node.leaf) {
				const box: Box = { node, x: cursor, y, w, links: [] };
				cursor += w + GAP;
				boxes.push(box);
				return box;
			}
			const kids = node.entries.map((e) => place(e.child!, depth + 1));
			const left = kids[0].x;
			const right = kids.at(-1)!.x + kids.at(-1)!.w;
			const x = Math.max((left + right) / 2 - w / 2, 0);
			const box: Box = {
				node,
				x,
				y,
				w,
				links: kids.map((k, i) => ({ from: i, to: { x: k.x + k.w / 2, y: k.y } }))
			};
			boxes.push(box);
			return box;
		};
		place(tree, 0);
		const width = Math.max(cursor - GAP, ...boxes.map((b) => b.x + b.w), CELL + 2 * PAD);
		const height = Math.max(...boxes.map((b) => b.y)) + H + 2 * PAD;
		return { boxes, width, height };
	});
	const onPath = (id: number) => path.includes(id);
</script>

<svg
	class="cftree"
	viewBox="-2 -2 {layout.width + 4} {layout.height + 4}"
	style:max-width="{Math.max(layout.width + 4, 120)}px"
	role="img"
	aria-label={label}
>
	{#each layout.boxes as b (b.node.id)}
		{#each b.links as l (l.from)}
			<line
				class="link"
				x1={b.x + PAD + (l.from + 0.5) * CELL}
				y1={b.y + PAD + H}
				x2={l.to.x}
				y2={l.to.y}
			/>
		{/each}
	{/each}
	{#each layout.boxes as b (b.node.id)}
		<rect
			class="node"
			class:on={onPath(b.node.id)}
			x={b.x}
			y={b.y}
			width={b.w}
			height={H + 2 * PAD}
			rx="4"
		/>
		{#each b.node.entries as e, i (e.id)}
			{@const cx = b.x + PAD + i * CELL}
			<rect
				class="cell"
				class:leafcell={b.node.leaf}
				class:hit={e.id === entry}
				x={cx + 1}
				y={b.y + PAD}
				width={CELL - 2}
				height={H}
				rx="3"
				style="--c: {b.node.leaf ? entryColor(e.id, b.node.id) : 'var(--surface)'}"
			/>
			<text class="n" x={cx + CELL / 2} y={b.y + PAD + H / 2}>{e.n}</text>
		{/each}
	{/each}
</svg>

<style>
	.cftree {
		display: block;
		width: 100%;
		height: auto;
		margin: 0 auto;
		overflow: visible;
	}
	.link {
		stroke: var(--ink-2);
		stroke-width: 1.2;
	}
	.node {
		fill: var(--surface);
		stroke: var(--axis);
		stroke-width: 1;
	}
	.node.on {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.cell {
		fill: color-mix(in srgb, var(--c) 10%, var(--surface));
		stroke: var(--border);
	}
	.cell.leafcell {
		fill: color-mix(in srgb, var(--c) 35%, var(--surface));
	}
	.cell.hit {
		stroke: var(--ink);
		stroke-width: 2.5;
	}
	.n {
		font-size: 11px;
		fill: var(--ink);
		text-anchor: middle;
		dominant-baseline: central;
		font-variant-numeric: tabular-nums;
	}
</style>
