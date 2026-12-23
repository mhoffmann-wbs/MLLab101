<script lang="ts" module>
	export type NetworkSelection =
		/** Unit `index` of column `layer` (0 = inputs, last = outputs). */
		| { kind: 'node'; layer: number; index: number }
		/** The weight from unit `from` of column `layer` to unit `to` of column `layer + 1`. */
		| { kind: 'edge'; layer: number; from: number; to: number };

	export const sameSelection = (a: NetworkSelection | null, b: NetworkSelection | null) =>
		!!a &&
		!!b &&
		a.kind === b.kind &&
		a.layer === b.layer &&
		(a.kind === 'node' && b.kind === 'node'
			? a.index === b.index
			: a.kind === 'edge' && b.kind === 'edge' && a.from === b.from && a.to === b.to);
</script>

<!--
	A small fully-connected network: units in columns (inputs, hidden layers, outputs), one edge per
	weight. Edge width is proportional to |w|; the sign is shown by colour AND by dashing (solid blue =
	positive, dashed grey = negative). Optional: unit labels, a value per unit (e.g. its activation),
	the bias under each non-input unit, and a selection that can be changed by click or Enter/Space.
-->
<script lang="ts">
	import type { Layer } from '#lib/ml/nn.ts';

	let {
		layers,
		labels,
		values,
		emphasis,
		showBias = false,
		selected = null,
		onselect,
		height = 240,
		label,
		columnTitles,
		maxWeight = 10,
		format = (v: number) => (Math.round(v * 100) / 100).toString().replace('-', '−'),
		describeEdge = (w: number, c: { layer: number; from: number; to: number }) =>
			`Weight from unit ${c.from + 1} of column ${c.layer + 1} to unit ${c.to + 1} of column ${c.layer + 2}: ${w}`,
		describeNode = (c: { layer: number; index: number }) =>
			`Unit ${c.index + 1} of column ${c.layer + 1}`
	}: {
		/** Weights layer by layer, as in `Mlp.layers`: layer l connects column l to column l + 1. */
		layers: Layer[];
		/** Text shown next to each unit, one array per column (inputs first); missing entries are skipped. */
		labels?: (string | undefined)[][];
		/** A number written inside each unit, one array per column, e.g. `forward(net, x).a`. */
		values?: (number | undefined)[][];
		/** Draw everything else faded, e.g. to point at the units and weights a step uses. */
		emphasis?: {
			edges?: (c: { layer: number; from: number; to: number }) => boolean;
			nodes?: (c: { layer: number; index: number }) => boolean;
		};
		/** Write each non-input unit's bias below it. */
		showBias?: boolean;
		selected?: NetworkSelection | null;
		/** Makes units and edges clickable and focusable. */
		onselect?: (s: NetworkSelection) => void;
		height?: number;
		/** Accessible description of the whole diagram. */
		label: string;
		/** Heading above each column (e.g. "input", "hidden", "output"). */
		columnTitles?: string[];
		/** |w| that gets the thickest line. */
		maxWeight?: number;
		format?: (v: number) => string;
		describeEdge?: (w: number, c: { layer: number; from: number; to: number }) => string;
		describeNode?: (c: { layer: number; index: number }) => string;
	} = $props();

	let width = $state(0);

	const sizes = $derived([layers[0].W.length, ...layers.map((L) => L.b.length)]);
	const R = 17;
	const TOP = $derived(columnTitles ? 26 : 12);
	const BOTTOM = $derived(showBias ? 30 : 14);
	const LEFT = $derived(labels?.[0] ? 62 : 24);
	const RIGHT = $derived(labels?.[sizes.length - 1] ? 74 : 24);

	const colX = (l: number) =>
		sizes.length === 1
			? width / 2
			: LEFT + (l * Math.max(0, width - LEFT - RIGHT)) / (sizes.length - 1);
	const nodeY = (l: number, i: number) => {
		const n = sizes[l];
		const span = Math.max(0, height - TOP - BOTTOM - 2 * R);
		const gap = n > 1 ? Math.min(84, span / (n - 1)) : 0;
		return TOP + R + (span - gap * (n - 1)) / 2 + i * gap;
	};
	const strokeOf = (w: number) => 0.8 + 5 * Math.min(1, Math.abs(w) / maxWeight);

	const edges = $derived(
		layers.flatMap((L, l) =>
			L.W.flatMap((row, i) => row.map((w, j) => ({ layer: l, from: i, to: j, w })))
		)
	);
	// Unselected edges first, the selected one last so it is drawn on top.
	const sortedEdges = $derived(
		[...edges].sort(
			(a, b) =>
				Number(sameSelection(selected, { kind: 'edge', ...a })) -
				Number(sameSelection(selected, { kind: 'edge', ...b }))
		)
	);

	const act = (e: KeyboardEvent, s: NetworkSelection) => {
		if (e.key === 'Enter' || e.key === ' ') {
			e.preventDefault();
			onselect?.(s);
		}
	};
	const sel = $derived(selected?.kind === 'edge' ? selected : null);
</script>

<div class="net" bind:clientWidth={width} style:height="{height}px">
	{#if width > 0}
		<svg {width} {height} role={onselect ? 'group' : 'img'} aria-label={label}>
			{#if columnTitles}
				{#each columnTitles as title, l (l)}
					<text class="title" x={colX(l)} y="12" text-anchor="middle">{title}</text>
				{/each}
			{/if}
			{#each sortedEdges as e (`${e.layer}-${e.from}-${e.to}`)}
				{@const s = { kind: 'edge' as const, layer: e.layer, from: e.from, to: e.to }}
				{@const isSel = sameSelection(selected, s)}
				{@const x1 = colX(e.layer) + R}
				{@const x2 = colX(e.layer + 1) - R}
				{@const y1 = nodeY(e.layer, e.from)}
				{@const y2 = nodeY(e.layer + 1, e.to)}
				<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
				<g
					class="edge"
					class:sel={isSel}
					class:dim={!!emphasis && !isSel && !(emphasis.edges?.(e) ?? false)}
					class:click={!!onselect}
					role={onselect ? 'button' : undefined}
					tabindex={onselect ? 0 : undefined}
					aria-label={onselect ? describeEdge(e.w, e) : undefined}
					aria-pressed={onselect ? isSel : undefined}
					onclick={() => onselect?.(s)}
					onkeydown={(ev) => act(ev, s)}
				>
					{#if isSel}
						<line class="halo" {x1} {y1} {x2} {y2} stroke-width={strokeOf(e.w) + 5} />
					{/if}
					<line
						class="w"
						class:neg={e.w < 0}
						{x1}
						{y1}
						{x2}
						{y2}
						stroke-width={strokeOf(e.w)}
						stroke-dasharray={e.w < 0 ? '6 4' : undefined}
					/>
					{#if onselect}<line class="hit" {x1} {y1} {x2} {y2} />{/if}
				</g>
			{/each}
			{#if sel}
				{@const t = 0.3}
				{@const x1 = colX(sel.layer) + R}
				{@const x2 = colX(sel.layer + 1) - R}
				{@const y1 = nodeY(sel.layer, sel.from)}
				{@const y2 = nodeY(sel.layer + 1, sel.to)}
				<text
					class="wlabel tabular"
					x={x1 + (x2 - x1) * t}
					y={y1 + (y2 - y1) * t - 6}
					text-anchor="middle">{format(layers[sel.layer].W[sel.from][sel.to])}</text
				>
			{/if}
			{#each sizes as n, l (l)}
				{#each [...Array(n).keys()] as i (i)}
					{@const s = { kind: 'node' as const, layer: l, index: i }}
					{@const isSel = sameSelection(selected, s)}
					{@const cx = colX(l)}
					{@const cy = nodeY(l, i)}
					{@const txt = labels?.[l]?.[i]}
					{@const v = values?.[l]?.[i]}
					<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
					<g
						class="node"
						class:sel={isSel}
						class:dim={!!emphasis && !isSel && !(emphasis.nodes?.({ layer: l, index: i }) ?? false)}
						class:click={!!onselect}
						role={onselect ? 'button' : undefined}
						tabindex={onselect ? 0 : undefined}
						aria-label={onselect ? describeNode({ layer: l, index: i }) : undefined}
						aria-pressed={onselect ? isSel : undefined}
						onclick={() => onselect?.(s)}
						onkeydown={(ev) => act(ev, s)}
					>
						<circle {cx} {cy} r={R} />
						{#if v !== undefined}
							<text class="val tabular" x={cx} y={cy + 4} text-anchor="middle">{format(v)}</text>
						{/if}
					</g>
					{#if txt}
						{#if l === 0}
							<text class="lab" x={cx - R - 6} y={cy + 4} text-anchor="end">{txt}</text>
						{:else if l === sizes.length - 1}
							<text class="lab" x={cx + R + 6} y={cy + 4} text-anchor="start">{txt}</text>
						{:else}
							<text class="lab" x={cx} y={cy - R - 5} text-anchor="middle">{txt}</text>
						{/if}
					{/if}
					{#if showBias && l > 0}
						<text class="bias tabular" x={cx} y={cy + R + 13} text-anchor="middle"
							>b = {format(layers[l - 1].b[i])}</text
						>
					{/if}
				{/each}
			{/each}
		</svg>
	{/if}
</div>

<style>
	.net {
		width: 100%;
		position: relative;
	}
	svg {
		display: block;
		overflow: visible;
		font-family: var(--font);
	}
	.w {
		stroke: var(--series-1);
		stroke-linecap: round;
		fill: none;
	}
	.w.neg {
		stroke: var(--ink-2);
	}
	.halo {
		stroke: var(--ink);
		stroke-opacity: 0.25;
		stroke-linecap: round;
	}
	.hit {
		stroke: transparent;
		stroke-width: 14;
		pointer-events: stroke;
	}
	.edge.dim,
	.node.dim {
		opacity: 0.3;
	}
	.edge.click,
	.node.click {
		cursor: pointer;
	}
	.edge:focus-visible,
	.node:focus-visible {
		outline: none;
	}
	.edge:focus-visible .w {
		stroke: var(--ink);
	}
	.node circle {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.node.sel circle,
	.node:focus-visible circle {
		stroke: var(--ink);
		stroke-width: 3;
	}
	.node.click:hover circle {
		stroke: var(--ink);
	}
	.val {
		font-size: 11px;
		fill: var(--ink);
		pointer-events: none;
	}
	.lab,
	.bias,
	.wlabel,
	.title {
		font-size: 11.5px;
		fill: var(--ink-2);
		pointer-events: none;
	}
	.wlabel {
		fill: var(--ink);
		font-weight: 700;
		paint-order: stroke;
		stroke: var(--surface);
		stroke-width: 3px;
	}
	.title {
		font-size: 12px;
	}
</style>
