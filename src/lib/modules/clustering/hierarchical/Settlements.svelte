<!--
	Second example of the hierarchical-clustering module: 40 houses in three settlements (a long
	river village, a town, a hamlet, two lone farms). Too many to merge by hand: in You mode the
	algorithm builds the tree for the linkage you choose and you place the cut; in Algorithm mode
	all four linkages grow their trees side by side and are cut into the same number of clusters.
-->
<script lang="ts">
	import { scaleLinear, polygonHull } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		cutAtHeight,
		labelsAfter,
		linkage,
		type Linkage,
		type Merge
	} from '#lib/ml/hierarchical.ts';
	import { adjustedRandIndex } from '#lib/ml/kmeans.ts';
	import { settlementHouses, settlementOf, SETTLEMENT_BOUNDS } from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Dendrogram from '#lib/viz/Dendrogram.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonSettlements } from './python.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	const text = {
		en: {
			linkage: 'Linkage',
			single: 'Single',
			complete: 'Complete',
			average: 'Average',
			ward: 'Ward',
			hint: 'Forty houses are too many to merge by hand, so here the algorithm builds the tree for the linkage you choose. Your part: pick the linkage and drag the dashed cut line (or move its handle with the arrow keys) until the clusters match the settlements you see on the map.',
			cutInfo: 'Cut at {h}: {k} clusters. Agreement with the three settlements: {a}.',
			metric: 'Agreement with the settlements (adjusted Rand index)',
			bestLabel: 'Best linkage and cut',
			matched: 'Your clusters are exactly the three settlements.',
			cutLabel: 'Cut height',
			map: 'Map of 40 houses: a village along a river in the north, a town in the south-west, a hamlet in the south-east and two lone farms. Coloured by cluster.',
			tree: 'Dendrogram of the 40 houses under {l} linkage, with merge distance on the vertical axis and the dashed cut line.',
			km: 'km',
			distance: 'Merge distance',
			run: 'Run all four linkages',
			again: 'Run again',
			algStart:
				'Press the button: all four linkages start from 40 single houses and merge one pair per step.',
			algStep0: 'Every house is its own group.',
			algStep: 'Merge {s} of {m} in every tree.',
			algDone:
				'All four trees are complete. Choose how many clusters to cut them into; each tree is cut at the height that leaves that many.',
			clusters: 'Clusters',
			ari: 'Agreement {a}',
			panelMap: 'Map of the 40 houses, coloured by group under {l} linkage.',
			panelTree: 'Dendrogram under {l} linkage.'
		},
		de: {
			linkage: 'Linkage',
			single: 'Single',
			complete: 'Complete',
			average: 'Average',
			ward: 'Ward',
			hint: 'Vierzig Häuser sind zu viele, um sie von Hand zu verschmelzen. Hier baut der Algorithmus den Baum für das Linkage, das du wählst. Dein Teil: Wähle das Linkage und zieh die gestrichelte Schnittlinie (oder bewege ihren Griff mit den Pfeiltasten), bis die Cluster zu den Siedlungen passen, die du auf der Karte siehst.',
			cutInfo: 'Schnitt bei {h}: {k} Cluster. Übereinstimmung mit den drei Siedlungen: {a}.',
			metric: 'Übereinstimmung mit den Siedlungen (adjustierter Rand-Index)',
			bestLabel: 'Bestes Linkage und bester Schnitt',
			matched: 'Deine Cluster sind genau die drei Siedlungen.',
			cutLabel: 'Schnitthöhe',
			map: 'Karte mit 40 Häusern: ein Dorf entlang eines Flusses im Norden, eine Stadt im Südwesten, ein Weiler im Südosten und zwei einzelne Höfe. Nach Clustern eingefärbt.',
			tree: 'Dendrogramm der 40 Häuser beim {l}-Linkage, mit dem Verschmelzungsabstand auf der senkrechten Achse und der gestrichelten Schnittlinie.',
			km: 'km',
			distance: 'Verschmelzungsabstand',
			run: 'Alle vier Linkages ausführen',
			again: 'Neu abspielen',
			algStart:
				'Drück den Knopf: Alle vier Linkages starten mit 40 einzelnen Häusern und verschmelzen pro Schritt ein Paar.',
			algStep0: 'Jedes Haus ist eine eigene Gruppe.',
			algStep: 'Verschmelzung {s} von {m} in jedem Baum.',
			algDone:
				'Alle vier Bäume sind fertig. Wähle, in wie viele Cluster sie geschnitten werden; jeder Baum wird auf der Höhe geschnitten, die so viele übrig lässt.',
			clusters: 'Cluster',
			ari: 'Übereinstimmung {a}',
			panelMap: 'Karte der 40 Häuser, nach Gruppen beim {l}-Linkage eingefärbt.',
			panelTree: 'Dendrogramm beim {l}-Linkage.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const houses = settlementHouses;
	const n = houses.length;
	const X = houses.map((h) => [h.x, h.y]);
	const PALETTE = [1, 2, 3, 4, 5, 6, 7, 8].map((i) => `var(--series-${i})`);
	const METHODS: Linkage[] = ['single', 'complete', 'average', 'ward'];
	const MERGES = Object.fromEntries(METHODS.map((m) => [m, linkage(X, m)])) as Record<
		Linkage,
		Merge[]
	>;
	/** Height halfway between the merge that leaves k clusters and the next one. */
	const heightFor = (merges: Merge[], k: number) =>
		(merges[n - k - 1].distance + merges[n - k].distance) / 2;
	/** A house inside cluster `id` (ids ≥ n are merges). */
	const firstLeaf = (id: number, ms: Merge[]): number =>
		id < n ? id : firstLeaf(ms[id - n].a, ms);
	const ariOf = (labels: number[]) => adjustedRandIndex(settlementOf, labels);
	/** The best any linkage and cut can do (average or Ward at three clusters: 1). */
	const BEST = Math.max(
		...METHODS.flatMap((m) =>
			Array.from({ length: n - 1 }, (_, i) => ariOf(labelsAfter(MERGES[m], n, i + 1)))
		)
	);
	const START_K = 5;

	let mode = $state<'manual' | 'model'>('manual');
	let method = $state<Linkage>('single');
	let cutOverride = $state<number | null>(null);
	let k = $state(3);
	const stepper = new Stepper({ interval: 250 });

	const merges = $derived(MERGES[method]);
	const cut = $derived(cutOverride ?? heightFor(merges, START_K));
	const youLabels = $derived(cutAtHeight(merges, n, cut));
	const youK = $derived(new Set(youLabels).size);
	const youAri = $derived(ariOf(youLabels));

	const step = $derived(stepper.length ? stepper.index : 0);
	const atEnd = $derived(stepper.length > 0 && stepper.atEnd);

	/** What one panel of the Algorithm mode shows: labels, tree so far, newest group, cut. */
	const panels = $derived(
		METHODS.map((m) => {
			const ms = MERGES[m];
			const h = heightFor(ms, k);
			const labels = atEnd ? cutAtHeight(ms, n, h) : labelsAfter(ms, n, step);
			return {
				method: m,
				merges: atEnd ? ms : ms.slice(0, step),
				labels,
				cut: atEnd ? h : undefined,
				highlight: !atEnd && step > 0 ? step - 1 : undefined,
				ari: atEnd ? ariOf(labels) : null,
				yMax: ms[n - 2].distance * 1.06
			};
		})
	);

	$effect(() => () => stepper.pause());

	function setMethod(next: Linkage) {
		method = next;
		cutOverride = null;
	}
	function run() {
		stepper.load(n);
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		cutOverride = null;
		k = 3;
	}

	function groupsOf(labels: number[]) {
		const g: number[][] = [];
		labels.forEach((l, i) => (g[l] ??= []).push(i));
		return g.map((members, id) => ({ id, members }));
	}
	/** At a cut, colours follow the cluster numbers; while merging, a group keeps its first house's colour. */
	const colorOf = (g: { id: number; members: number[] }, atCut: boolean) =>
		atCut
			? PALETTE[g.id % PALETTE.length]
			: g.members.length > 1
				? PALETTE[g.members[0] % PALETTE.length]
				: 'var(--ink-2)';

	function blob(members: number[], x: (v: number) => number, y: (v: number) => number): string {
		const pts = members.map((i) => [x(houses[i].x), y(houses[i].y)] as [number, number]);
		const hull = polygonHull(pts) ?? pts;
		return 'M' + hull.map(([px, py]) => `${px.toFixed(1)},${py.toFixed(1)}`).join('L') + 'Z';
	}

	let width = $state(0);
	const mapHeight = $derived(Math.round(Math.min(Math.max(width * 0.42, 260), 400)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const methodOptions = $derived(METHODS.map((m) => ({ value: m, label: L[m] })));
	const kOptions = [2, 3, 4, 5, 6].map((v) => ({ value: v, label: String(v) }));
	const dist = (v: number) => fmt(lang, v, 2);
	const score = (v: number) => fmt(lang, v, 2);

	const message = $derived.by(() => {
		if (mode === 'manual') return L.hint;
		if (!stepper.length) return L.algStart;
		if (atEnd) return L.algDone;
		if (step === 0) return L.algStep0;
		return fill(L.algStep, { s: step, m: n - 1 });
	});

	$effect(() => {
		code = pythonSettlements({
			points: houses.map((h) => [h.x, h.y]),
			groups: settlementOf,
			k: mode === 'model' ? k : youK,
			yours: mode === 'manual' ? { method, cut } : undefined
		});
	});
</script>

{#snippet map(
	labels: number[],
	atCut: boolean,
	highlightGroup: number | null,
	height: number,
	label: string,
	r: number
)}
	<Chart {label} {height}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const x = scaleLinear().domain(SETTLEMENT_BOUNDS[0]).range([0, innerWidth])}
			{@const y = scaleLinear().domain(SETTLEMENT_BOUNDS[1]).range([innerHeight, 0])}
			<AxisY scale={y} {innerWidth} label={L.km} grid ticks={4} />
			{@const groups = groupsOf(labels)}
			<AxisX scale={x} {innerHeight} label={L.km} ticks={5} />
			{#each groups as g (g.id)}
				{#if g.members.length > 1}
					<path
						class="blob"
						class:hl={highlightGroup === g.id}
						style:--w={`${r * 3}px`}
						d={blob(g.members, x, y)}
						style:--c={colorOf(g, atCut)}
					/>
				{/if}
			{/each}
			{#each houses as h, i (i)}
				<circle class="pt" cx={x(h.x)} cy={y(h.y)} {r} fill={colorOf(groups[labels[i]], atCut)} />
			{/each}
		{/snippet}
	</Chart>
{/snippet}

<div class="controls">
	{#if mode === 'manual'}
		<div class="field">
			<span class="label">{L.linkage}</span>
			<SegmentedControl
				label={L.linkage}
				options={methodOptions}
				bind:value={() => method, setMethod}
			/>
		</div>
	{/if}
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>
	{#if mode === 'model' && atEnd}
		<div class="field">
			<span class="label">{L.clusters}</span>
			<SegmentedControl label={L.clusters} options={kOptions} bind:value={k} />
		</div>
	{/if}
</div>

<div class="buttons">
	{#if mode === 'model'}
		<Button variant="primary" onclick={run}>{stepper.length ? L.again : L.run}</Button>
	{/if}
	<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
</div>
{#if mode === 'model'}<PlayControls {stepper} />{/if}

<p class="msg">{message}</p>

{#if mode === 'manual'}
	<div class="main" bind:clientWidth={width}>
		<div class="plot">
			{@render map(youLabels, true, null, mapHeight, L.map, 5)}
		</div>
		<div class="plot">
			<Chart
				label={fill(L.tree, { l: L[method] })}
				height={mapHeight}
				margin={{ top: 12, right: 16, bottom: 20, left: 48 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear()
						.domain([-0.5, n - 0.5])
						.range([0, innerWidth])}
					{@const y = scaleLinear()
						.domain([0, merges[n - 2].distance * 1.06])
						.range([innerHeight, 0])
						.nice()}
					<AxisY scale={y} {innerWidth} label={L.distance} grid ticks={5} />
					<Dendrogram
						{merges}
						{n}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						colors={PALETTE}
						{cut}
						oncut={(h) => (cutOverride = h)}
						cutLabel={L.cutLabel}
					/>
				{/snippet}
			</Chart>
		</div>
	</div>
	<div class="readout">
		<Scoreboard
			metric={L.metric}
			yours={youAri}
			best={BEST}
			bestLabel={L.bestLabel}
			matchedText={L.matched}
			format={score}
			higherIsBetter
			showGap={false}
		/>
		<p class="note">{fill(L.cutInfo, { h: dist(cut), k: youK, a: score(youAri) })}</p>
	</div>
{:else}
	<div class="grid" bind:clientWidth={width}>
		{#each panels as p (p.method)}
			{@const newest =
				p.highlight === undefined ? null : p.labels[firstLeaf(n + p.highlight, p.merges)]}
			<figure class="card">
				<figcaption>
					<strong>{L[p.method]}</strong>
					{#if p.ari !== null}<span class="ari">{fill(L.ari, { a: score(p.ari) })}</span>{/if}
				</figcaption>
				{@render map(p.labels, atEnd, newest, 210, fill(L.panelMap, { l: L[p.method] }), 3.5)}
				<Chart
					label={fill(L.panelTree, { l: L[p.method] })}
					height={150}
					margin={{ top: 8, right: 12, bottom: 12, left: 48 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear()
							.domain([-0.5, n - 0.5])
							.range([0, innerWidth])}
						{@const y = scaleLinear().domain([0, p.yMax]).range([innerHeight, 0]).nice()}
						<AxisY scale={y} {innerWidth} label={L.distance} grid ticks={3} />
						<Dendrogram
							merges={p.merges}
							{n}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							colors={PALETTE}
							cut={p.cut}
							highlight={p.highlight}
						/>
					{/snippet}
				</Chart>
			</figure>
		{/each}
	</div>
{/if}

<style>
	.controls {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 2rem;
	}
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.msg {
		margin: 0;
		min-height: 2.6em;
		font-size: 0.95rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.grid {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 1rem;
	}
	.card {
		margin: 0;
		min-width: 0;
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.5rem 0.6rem;
	}
	figcaption {
		display: flex;
		justify-content: space-between;
		gap: 0.5rem;
		font-size: 0.95rem;
	}
	.ari {
		color: var(--ink-2);
		font-variant-numeric: tabular-nums;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.blob {
		fill: color-mix(in srgb, var(--c) 18%, transparent);
		stroke: color-mix(in srgb, var(--c) 28%, transparent);
		stroke-width: var(--w);
		stroke-linejoin: round;
	}
	.blob.hl {
		fill: color-mix(in srgb, var(--c) 32%, transparent);
		stroke: color-mix(in srgb, var(--c) 48%, transparent);
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
	@media (max-width: 560px) {
		.grid {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
