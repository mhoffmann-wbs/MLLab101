<!--
	Hierarchical clustering in the playground. You: drag the cut line across the dendrogram; the
	points below it form your clusters. Algorithm: the merges one after another (many at a time at
	the start, one at a time at the end) until k clusters are left.
-->
<script lang="ts">
	import { scaleLinear, scaleSqrt } from 'd3';
	import { fmt, t } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import { cutAtHeight, labelsAfter, type Merge } from '#lib/ml/hierarchical.ts';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Chart from '#lib/viz/Chart.svelte';
	import Dendrogram from '#lib/viz/Dendrogram.svelte';
	import Button from '#lib/ui/Button.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import ClusterPlot from '../ClusterPlot.svelte';
	import ScoreNote from '../ScoreNote.svelte';
	import ViewLayout from '../ViewLayout.svelte';
	import {
		clusterColor,
		runModel,
		scoreLabels,
		type FitMode,
		type Settings
	} from '../playground.ts';
	import { fill, viewText } from '../viewText.ts';

	let {
		mode = $bindable('manual'),
		X,
		truth,
		settings,
		lang
	}: {
		mode?: FitMode;
		X: number[][];
		truth: number[] | null;
		settings: Settings;
		lang: Lang;
	} = $props();

	const text = {
		en: {
			hint: 'Drag the dashed cut line (or use the arrow keys on its handle): everything that is joined below the line forms one cluster.',
			run: 'Run step by step',
			again: 'Run again',
			runNote: 'Merge by merge from {n} single points down to {k} clusters ({linkage} linkage).',
			idle: 'Showing the finished result for k = {k}. Run it step by step to watch the merges.',
			step: 'Merge {m} of {total}: two clusters at distance {h} join.',
			start: 'Start: every point is its own cluster.',
			done: 'Done: {k} clusters left.',
			clusters: '{k} cluster(s) at merge distance {h}.',
			clustersNone: '{k} cluster(s) (nothing merged yet).',
			cutInfo: 'Your cut at {h} gives {k} cluster(s).',
			grey: 'Hollow grey points are still alone in their cluster.',
			distance: 'Distance (√ scale)',
			cutLabel: 'Cut height',
			algoLabel: 'Algorithm (k = {k})',
			chart: 'Scatter plot of the data points coloured by cluster.',
			tree: 'Dendrogram of the merges, with merge distance on a square-root scale on the vertical axis.'
		},
		de: {
			hint: 'Zieh die gestrichelte Schnittlinie (oder nutze die Pfeiltasten am Griff): Alles, was unterhalb der Linie verbunden ist, bildet einen Cluster.',
			run: 'Schritt für Schritt starten',
			again: 'Nochmal starten',
			runNote:
				'Verschmelzung für Verschmelzung von {n} Einzelpunkten bis zu {k} Clustern ({linkage}-Linkage).',
			idle: 'Gezeigt wird das fertige Ergebnis für k = {k}. Starte es schrittweise, um die Verschmelzungen zu sehen.',
			step: 'Verschmelzung {m} von {total}: zwei Cluster im Abstand {h} werden verbunden.',
			start: 'Start: Jeder Punkt ist ein eigener Cluster.',
			done: 'Fertig: {k} Cluster übrig.',
			clusters: '{k} Cluster bei Verschmelzungsabstand {h}.',
			clustersNone: '{k} Cluster (noch nichts verschmolzen).',
			cutInfo: 'Dein Schnitt bei {h} ergibt {k} Cluster.',
			grey: 'Hohle graue Punkte sind noch allein in ihrem Cluster.',
			distance: 'Abstand (√-Skala)',
			cutLabel: 'Schnitthöhe',
			algoLabel: 'Algorithmus (k = {k})',
			chart: 'Streudiagramm der Datenpunkte, nach Cluster eingefärbt.',
			tree: 'Dendrogramm der Verschmelzungen, der Verschmelzungsabstand steht auf einer Wurzel-Skala auf der senkrechten Achse.'
		}
	};
	const L = $derived(text[lang]);
	const V = $derived(viewText[lang]);

	const n = $derived(X.length);
	const algo = $derived(runModel('hierarchical', X, settings));
	const merges = $derived(algo.merges);
	const kEnd = $derived(Math.max(1, Math.min(settings.k, n)));

	/** Merge counts per step: batches early on, one merge per step for the last 15. */
	function schedule(total: number): number[] {
		const tail = Math.min(15, total);
		const head = total - tail;
		const batches = Math.min(head, 80);
		const out = [0];
		for (let i = 1; i <= batches; i++) out.push(Math.round((head * i) / batches));
		for (let i = 1; i <= tail; i++) out.push(head + i);
		return out.filter((m, i) => i === 0 || m !== out[i - 1]);
	}

	let run = $state.raw<{ merges: Merge[]; k: number; steps: number[] } | null>(null);
	const stepper = new Stepper({ interval: 150 });
	$effect(() => () => stepper.pause());
	$effect(() => {
		if (mode === 'manual') stepper.pause();
	});
	// A run belongs to the linkage (its merges) and k it started with
	const active = $derived(run && run.merges === merges && run.k === kEnd ? run : null);
	const m = $derived(
		active ? active.steps[Math.min(stepper.index, active.steps.length - 1)] : n - kEnd
	);
	const finished = $derived(!active || stepper.index >= active.steps.length - 1);

	function start() {
		const steps = schedule(n - kEnd);
		run = { merges, k: kEnd, steps };
		stepper.load(steps.length);
	}

	// Your cut, kept only for the linkage it was set on
	const yMax = $derived((merges.at(-1)?.distance ?? 1) * 1.05);
	let cutState = $state.raw<{ merges: Merge[]; h: number } | null>(null);
	const cut = $derived(cutState && cutState.merges === merges ? cutState.h : yMax);
	const yourLabels = $derived(cutAtHeight(merges, n, cut));

	const stepLabels = $derived(active ? labelsAfter(merges, n, m) : algo.labels);
	const shown = $derived(mode === 'manual' ? yourLabels : stepLabels);

	const sizes = $derived.by(() => {
		const s: Record<number, number> = {};
		for (const l of shown) s[l] = (s[l] ?? 0) + 1;
		return s;
	});
	/** Singletons are drawn as hollow grey points; the scores use the real labels. */
	const display = $derived(shown.map((l) => ((sizes[l] ?? 0) >= 2 ? l : -1)));
	const clusterCount = $derived(Object.keys(sizes).length);
	const colors = $derived(
		Object.keys(sizes)
			.map(Number)
			.sort((a, b) => a - b)
			.map((l) => ((sizes[l] ?? 0) >= 2 ? clusterColor(l) : 'var(--ink-2)'))
	);

	const yourScore = $derived(scoreLabels(X, truth, yourLabels));
	const algoScore = $derived(scoreLabels(X, truth, algo.labels));
	const stepScore = $derived(active ? scoreLabels(X, truth, stepLabels) : null);
	const metric = $derived(V[algoScore.kind]);
	const num = (v: number) => (Number.isFinite(v) ? v : 0);
	const fmt2 = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 2) : '–');
	const dist = (h: number) => fmt(lang, h, 2);

	const treeMerges = $derived(mode === 'manual' ? merges : merges.slice(0, m));
	const highlight = $derived(mode === 'model' && active && m > 0 ? m - 1 : undefined);
	const latest = $derived(m > 0 ? merges[m - 1].distance : null);
</script>

<ViewLayout bind:mode {lang}>
	{#snippet controls()}
		{#if mode === 'model'}
			<div class="buttons">
				<Button variant="primary" onclick={start}>{active ? L.again : L.run}</Button>
			</div>
		{/if}
	{/snippet}
	{#snippet status()}
		{#if mode === 'model'}
			{#if active}<PlayControls {stepper} />{/if}
			<p class="phase" role="status">
				{#if !active}
					{fill(L.idle, { k: kEnd })}
				{:else if m === 0}
					{L.start}
				{:else if finished}
					{fill(L.done, { k: n - m })}
				{:else}
					{fill(L.step, { m, total: n - kEnd, h: dist(merges[m - 1].distance) })}
				{/if}
			</p>
		{/if}
	{/snippet}
	{#snippet plot()}
		<ClusterPlot
			{X}
			labels={display}
			label={L.chart}
			pointClass={(i) => (display[i] < 0 ? 'unassigned' : '')}
		/>
		<div class="tree">
			<Chart label={L.tree} height={220} margin={{ top: 10, right: 12, bottom: 10, left: 44 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear()
						.domain([-0.5, n - 0.5])
						.range([0, innerWidth])}
					{@const y = scaleSqrt().domain([0, yMax]).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={L.distance} grid ticks={5} />
					<Dendrogram
						merges={treeMerges}
						{n}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						{colors}
						cut={mode === 'manual' ? cut : undefined}
						oncut={mode === 'manual' ? (h) => (cutState = { merges, h }) : undefined}
						cutLabel={L.cutLabel}
						{highlight}
					/>
				{/snippet}
			</Chart>
		</div>
		{#if mode === 'manual'}
			<p class="hint">{L.hint}</p>
		{/if}
	{/snippet}
	{#snippet readout()}
		<Scoreboard
			{metric}
			higherIsBetter
			yours={mode === 'model' && active ? num(stepScore?.value ?? 0) : num(yourScore.value)}
			yoursLabel={mode === 'model' && active ? t(lang, 'fit.current') : undefined}
			yoursColor={mode === 'model' && active ? 'var(--series-2)' : undefined}
			best={num(algoScore.value)}
			bestLabel={fill(L.algoLabel, { k: kEnd })}
			matchedText={mode === 'model' ? '' : undefined}
			format={fmt2}
		/>
		<ScoreNote kind={algoScore.kind} {lang} />
		{#if mode === 'manual'}
			<p class="note strong">{fill(L.cutInfo, { h: dist(cut), k: clusterCount })}</p>
		{:else}
			<p class="note strong">
				{latest === null
					? fill(L.clustersNone, { k: clusterCount })
					: fill(L.clusters, { k: clusterCount, h: dist(latest) })}
			</p>
			<p class="note">
				{fill(L.runNote, { n, k: kEnd, linkage: settings.linkage })}
			</p>
		{/if}
		{#if display.some((l) => l < 0)}
			<p class="note">{L.grey}</p>
		{/if}
	{/snippet}
</ViewLayout>

<style>
	.tree {
		margin-top: 0.5rem;
	}
</style>
