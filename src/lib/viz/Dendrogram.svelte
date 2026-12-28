<!--
	Dendrogram of agglomerative merges (`linkage` in lib/ml/hierarchical.ts), drawn inside a
	<Chart> snippet. Leaves sit on the x axis in dendrogram order (x scale domain: leaf positions
	−0.5 … n − 0.5), merge heights on the y scale. `merges` may be partial (the merges made so far).
	With `cut`, links below the cut are coloured by the cluster they end up in; with `oncut`, the cut
	line can be dragged or moved with the arrow keys.
-->
<script lang="ts">
	import { cutAtHeight, dendrogramLayout, type Merge } from '#lib/ml/hierarchical.ts';
	import type { InvertibleScale } from './types';

	let {
		merges,
		n,
		xScale,
		yScale,
		innerWidth,
		innerHeight,
		leafLabels,
		colors = [],
		cut,
		oncut,
		cutLabel = 'Cut height',
		highlight
	}: {
		merges: Merge[];
		n: number;
		xScale: InvertibleScale;
		yScale: InvertibleScale;
		innerWidth: number;
		innerHeight: number;
		/** Text under each leaf, indexed by point (e.g. A, B, C). */
		leafLabels?: string[];
		/** Colour per cluster below the cut (cluster numbers from `cutAtHeight`, by first point). */
		colors?: string[];
		cut?: number;
		oncut?: (height: number) => void;
		/** Accessible name of the cut handle. */
		cutLabel?: string;
		/** Index of a merge to emphasise (e.g. the latest one). */
		highlight?: number;
	} = $props();

	const layout = $derived(dendrogramLayout(merges, n));
	const clusterOf = $derived(cut === undefined ? null : cutAtHeight(merges, n, cut));
	const color = (cluster: number) => colors[cluster % Math.max(1, colors.length)] ?? 'var(--ink-2)';
	/** A merge below the cut takes its cluster's colour (as scipy does); merges above it stay grey. */
	const mergeColor = (i: number) =>
		clusterOf && merges[i].distance <= cut! ? color(clusterOf[firstLeaf(n + i)]) : 'var(--ink-2)';
	const firstLeaf = (id: number): number => (id < n ? id : firstLeaf(merges[id - n].a));
	const leafColor = (leaf: number) => (clusterOf ? color(clusterOf[leaf]) : 'var(--ink-2)');

	const links = $derived(
		merges.map((m, i) => {
			const node = layout.nodes[n + i];
			const left = layout.nodes[m.a];
			const right = layout.nodes[m.b];
			const top = yScale(node.height);
			return {
				i,
				leftPath: `M${xScale(left.x)},${yScale(left.height)}V${top}H${xScale(node.x)}`,
				rightPath: `M${xScale(node.x)},${top}H${xScale(right.x)}V${yScale(right.height)}`,
				color: mergeColor(i)
			};
		})
	);

	const [hMin, hMax] = $derived(yScale.domain());
	const clamp = (h: number) => Math.min(Math.max(h, Math.min(hMin, hMax)), Math.max(hMin, hMax));

	let dragging = $state(false);
	function setFromPointer(e: PointerEvent) {
		const svg =
			(e.currentTarget as SVGElement).ownerSVGElement ?? (e.currentTarget as SVGSVGElement);
		const pt = svg.createSVGPoint();
		pt.x = e.clientX;
		pt.y = e.clientY;
		const ctm = (e.currentTarget as SVGGraphicsElement).getScreenCTM();
		if (!ctm) return;
		const local = pt.matrixTransform(ctm.inverse());
		oncut?.(clamp(yScale.invert(local.y)));
	}
	function onkeydown(e: KeyboardEvent) {
		if (cut === undefined || !oncut) return;
		const step = (Math.abs(hMax - hMin) / 100) * (e.shiftKey ? 10 : 1);
		if (e.key === 'ArrowUp' || e.key === 'ArrowRight') oncut(clamp(cut + step));
		else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') oncut(clamp(cut - step));
		else return;
		e.preventDefault();
	}
</script>

<g class="dendrogram">
	{#each links as l (l.i)}
		<path d={l.leftPath} stroke={l.color} class:hl={highlight === l.i} />
		<path d={l.rightPath} stroke={l.color} class:hl={highlight === l.i} />
	{/each}
	{#each layout.leaves as leaf (leaf)}
		<circle
			cx={xScale(layout.nodes[leaf].x)}
			cy={yScale(0)}
			r={Math.max(0.8, Math.min(3, (0.35 * innerWidth) / Math.max(1, n)))}
			fill={leafColor(leaf)}
		/>
		{#if leafLabels}
			<text class="leaf" x={xScale(layout.nodes[leaf].x)} y={yScale(0) + 16} text-anchor="middle"
				>{leafLabels[leaf]}</text
			>
		{/if}
	{/each}

	{#if cut !== undefined}
		{@const y = yScale(cut)}
		{#if oncut}
			<rect
				class="catcher"
				x={0}
				y={0}
				width={innerWidth}
				height={innerHeight}
				role="presentation"
				onpointerdown={(e) => {
					dragging = true;
					(e.currentTarget as Element).setPointerCapture(e.pointerId);
					setFromPointer(e);
				}}
				onpointermove={(e) => dragging && setFromPointer(e)}
				onpointerup={() => (dragging = false)}
				onpointercancel={() => (dragging = false)}
			/>
		{/if}
		<line class="cut" x1={0} x2={innerWidth} y1={y} y2={y} />
		{#if oncut}
			<g
				class="handle"
				role="slider"
				tabindex="0"
				aria-label={cutLabel}
				aria-valuemin={Math.min(hMin, hMax)}
				aria-valuemax={Math.max(hMin, hMax)}
				aria-valuenow={Number(cut.toFixed(2))}
				aria-valuetext={cut.toFixed(2)}
				{onkeydown}
			>
				<rect x={innerWidth - 22} y={y - 8} width="22" height="16" rx="4" />
				<path d="M{innerWidth - 15},{y - 3}l4,-3l4,3M{innerWidth - 15},{y + 3}l4,3l4,-3" />
			</g>
		{/if}
	{/if}
</g>

<style>
	path {
		fill: none;
		stroke-width: 2;
	}
	path.hl {
		stroke-width: 3.5;
	}
	.leaf {
		font-size: 12px;
		fill: var(--ink);
	}
	.catcher {
		fill: transparent;
		cursor: ns-resize;
		touch-action: none;
	}
	.cut {
		stroke: var(--ink);
		stroke-dasharray: 5 4;
		pointer-events: none;
	}
	.handle {
		cursor: ns-resize;
		outline: none;
	}
	.handle rect {
		fill: var(--surface);
		stroke: var(--ink);
	}
	.handle path {
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.handle:focus-visible rect {
		stroke-width: 3;
	}
</style>
