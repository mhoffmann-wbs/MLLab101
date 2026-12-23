<!--
	A decision tree as boxes and lines. Every node shows its question (or, for a leaf, its majority class),
	the number of samples, the impurity and a bar with the class counts. Left child = the answer is "yes".
	Nodes are compared by identity, so pass the same TreeNode objects to `selected`. With `onselect`,
	nodes are keyboard-accessible buttons. Wide trees scale down and then scroll sideways.
-->
<script lang="ts">
	import { isLeaf, type TreeNode } from '#lib/ml/tree.ts';
	import { argmax } from '#lib/ml/metrics.ts';

	let {
		tree,
		featureNames,
		classNames,
		classColors,
		impurityLabel = 'Gini',
		yesLabel = 'yes',
		noLabel = 'no',
		label,
		selected = null,
		onselect,
		format = (v: number) => v.toFixed(2),
		decimals = 1
	}: {
		tree: TreeNode;
		featureNames: string[];
		classNames: string[];
		/** One CSS colour per class, e.g. 'var(--series-1)'. */
		classColors: string[];
		/** Name of the impurity measure shown in each box. */
		impurityLabel?: string;
		yesLabel?: string;
		noLabel?: string;
		/** Accessible description of the diagram. */
		label: string;
		selected?: TreeNode | null;
		onselect?: (node: TreeNode) => void;
		/** Formats impurities. */
		format?: (v: number) => string;
		/** Decimals of the thresholds in the questions. */
		decimals?: number;
	} = $props();

	const BOX_W = 132;
	const BOX_H = 64;
	const GAP_X = 14;
	const GAP_Y = 34;
	const PAD = 6;

	interface Placed {
		node: TreeNode;
		x: number;
		y: number;
		parent: Placed | null;
	}

	const layout = $derived.by(() => {
		const placed: Placed[] = [];
		let slot = 0;
		const walk = (node: TreeNode, parent: Placed | null): Placed => {
			const me: Placed = { node, x: 0, y: PAD + node.depth * (BOX_H + GAP_Y), parent };
			placed.push(me);
			if (node.left && node.right) {
				const l = walk(node.left, me);
				const r = walk(node.right, me);
				me.x = (l.x + r.x) / 2;
			} else {
				me.x = PAD + slot * (BOX_W + GAP_X);
				slot++;
			}
			return me;
		};
		walk(tree, null);
		const width = PAD * 2 + slot * BOX_W + (slot - 1) * GAP_X;
		const height =
			PAD * 2 +
			(Math.max(...placed.map((p) => p.node.depth)) + 1) * BOX_H +
			Math.max(...placed.map((p) => p.node.depth)) * GAP_Y;
		return { placed, width, height };
	});

	const question = (n: TreeNode) =>
		`${featureNames[n.feature!]} ≤ ${Number(n.threshold!.toFixed(decimals))}?`;
	const majority = (n: TreeNode) => classNames[argmax(n.value)];
	const describe = (n: TreeNode) =>
		`${isLeaf(n) ? majority(n) : question(n)}, n = ${n.n}, ${n.value
			.map((c, k) => `${classNames[k]} ${c}`)
			.join(', ')}`;

	function onKey(e: KeyboardEvent, n: TreeNode) {
		if (e.key === 'Enter' || e.key === ' ') {
			e.preventDefault();
			onselect?.(n);
		}
	}
</script>

<div class="scroller">
	<svg
		viewBox="0 0 {layout.width} {layout.height}"
		style:min-width="{Math.min(layout.width, layout.width * 0.8)}px"
		style:max-width="{layout.width}px"
		role="group"
		aria-label={label}
	>
		{#each layout.placed as p (p.node)}
			{#if p.parent}
				{@const px = p.parent.x + BOX_W / 2}
				{@const py = p.parent.y + BOX_H}
				{@const cx = p.x + BOX_W / 2}
				{@const mid = (py + p.y) / 2}
				<path class="edge" d="M{px},{py}V{mid}H{cx}V{p.y}" />
				<text
					class="edge-label"
					x={(px + cx) / 2 + (cx < px ? -4 : 4)}
					y={mid - 4}
					text-anchor={cx < px ? 'end' : 'start'}
				>
					{p.parent.node.left === p.node ? yesLabel : noLabel}
				</text>
			{/if}
		{/each}
		{#each layout.placed as p (p.node)}
			{@const n = p.node}
			{@const total = Math.max(1, n.n)}
			<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
			<g
				class="node"
				class:leaf={isLeaf(n)}
				class:selected={selected === n}
				class:clickable={!!onselect}
				transform="translate({p.x},{p.y})"
				role={onselect ? 'button' : 'group'}
				tabindex={onselect ? 0 : undefined}
				aria-pressed={onselect ? selected === n : undefined}
				aria-label={describe(n)}
				onclick={() => onselect?.(n)}
				onkeydown={(e) => onKey(e, n)}
			>
				<rect class="box" width={BOX_W} height={BOX_H} rx="6" />
				<text class="q" x={BOX_W / 2} y="17" text-anchor="middle">
					{isLeaf(n) ? majority(n) : question(n)}
				</text>
				<text class="meta" x={BOX_W / 2} y="32" text-anchor="middle">
					n = {n.n} · {impurityLabel}
					{format(n.impurity)}
				</text>
				<g transform="translate(8,42)">
					{#each n.value as c, k (k)}
						{@const w = (c / total) * (BOX_W - 16)}
						{@const x0 = (n.value.slice(0, k).reduce((s, v) => s + v, 0) / total) * (BOX_W - 16)}
						{#if c > 0}
							<rect x={x0} width={w} height="10" fill={classColors[k]}>
								<title>{classNames[k]}: {c}</title>
							</rect>
						{/if}
					{/each}
				</g>
			</g>
		{/each}
	</svg>
</div>

<style>
	.scroller {
		overflow-x: auto;
	}
	svg {
		display: block;
		width: 100%;
		height: auto;
		font-family: var(--font);
	}
	.edge {
		fill: none;
		stroke: var(--axis);
		stroke-width: 1.5;
	}
	.edge-label {
		fill: var(--ink-2);
		font-size: 10px;
	}
	.box {
		fill: var(--surface);
		stroke: var(--axis);
		stroke-width: 1.5;
	}
	.leaf .box {
		fill: var(--surface-2);
	}
	.selected .box {
		stroke: var(--ink);
		stroke-width: 3;
	}
	.clickable {
		cursor: pointer;
	}
	.clickable:hover .box {
		stroke: var(--ink-2);
	}
	.clickable.selected:hover .box {
		stroke: var(--ink);
	}
	.node:focus {
		outline: none;
	}
	.node:focus-visible .box {
		stroke: var(--ink);
		stroke-width: 3;
		stroke-dasharray: 5 3;
	}
	.q {
		fill: var(--ink);
		font-size: 12px;
		font-weight: 600;
	}
	.meta {
		fill: var(--ink-2);
		font-size: 10.5px;
	}
</style>
