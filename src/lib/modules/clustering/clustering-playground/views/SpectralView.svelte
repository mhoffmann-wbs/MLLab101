<!--
	Spectral clustering in the playground. Left: the data with its k-nearest-neighbour graph.
	Right: the embedding (Laplacian eigenvectors 2 and 3), where points of one well-connected group
	pile up. You: click centres into the embedding, every point joins the nearest one. Algorithm:
	K-Means in the full k-dimensional embedding, step by step.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { fmt, t } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import { assignLabels, kmeansPath, kmeansPlusPlus, type KMeansStep } from '#lib/ml/kmeans.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import { components, graphEdges } from '#lib/ml/spectral.ts';
	import Button from '#lib/ui/Button.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import ClusterPlot from '../ClusterPlot.svelte';
	import ScoreNote from '../ScoreNote.svelte';
	import ViewLayout from '../ViewLayout.svelte';
	import {
		clusterColor,
		K_MAX,
		runModel,
		scoreLabels,
		spectralFor,
		spectralRows,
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
			hint: 'Click into the right plot to add a centre (up to {max}), drag to move, double-click to remove. Every point joins the nearest centre there. Points of one connected group pile up in the embedding, so a few centres in the right spots separate shapes that K-Means cannot separate in the original space.',
			empty: 'Click into the embedding plot (right) to place your first centre.',
			centre: 'Centre {n} at {x}, {y}',
			run: 'Run step by step',
			phaseInit: 'Start: k-means++ centres in the embedding, no point assigned yet.',
			phaseAssign: 'Assign every point to its nearest centre (in all {k} embedding dimensions).',
			phaseUpdate: 'Move every centre to the mean of its points.',
			phaseDone: 'Nothing changes any more: converged.',
			idle: 'The algorithm builds the graph, embeds the points and runs K-Means there (best of 10 starts). Run it step by step to watch the last part.',
			dataChart: 'Data points with the faint k-nearest-neighbour graph, coloured by cluster.',
			embedChart:
				'Spectral embedding: eigenvector 2 against eigenvector 3 of the graph Laplacian, points coloured by cluster, with the centres as large circles.',
			ev2: 'eigenvector 2',
			ev3: 'eigenvector 3',
			left: 'Data and graph',
			right: 'Embedding',
			components: 'Connected components of the graph: {c}',
			eigen: 'Smallest eigenvalues of the graph Laplacian',
			eigenChart: 'Bar chart of the smallest eigenvalues; the first {k} are highlighted.',
			eigenCaption:
				'As many near-zero eigenvalues as there are well-separated groups (the first {k} are highlighted).',
			unassigned: 'Add a centre to colour the points.',
			algoLabel: 'Spectral (k = {k}, {nn} neighbours)'
		},
		de: {
			hint: 'Klick in die rechte Grafik, um ein Zentrum zu setzen (bis zu {max}), zieh zum Verschieben, Doppelklick zum Entfernen. Jeder Punkt gehört zum nächsten Zentrum dort. Punkte einer zusammenhängenden Gruppe liegen in der Einbettung übereinander; mit wenigen Zentren an den richtigen Stellen trennst du Formen, die K-Means im Originalraum nicht trennen kann.',
			empty: 'Klick in die Einbettung (rechts), um dein erstes Zentrum zu setzen.',
			centre: 'Zentrum {n} bei {x}, {y}',
			run: 'Schrittweise ausführen',
			phaseInit: 'Start: k-means++-Zentren in der Einbettung, noch kein Punkt zugeordnet.',
			phaseAssign:
				'Jeden Punkt dem nächsten Zentrum zuordnen (in allen {k} Dimensionen der Einbettung).',
			phaseUpdate: 'Jedes Zentrum auf den Mittelwert seiner Punkte verschieben.',
			phaseDone: 'Nichts ändert sich mehr: konvergiert.',
			idle: 'Der Algorithmus baut den Graphen, bettet die Punkte ein und lässt dort K-Means laufen (beste von 10 Starts). Führ es schrittweise aus, um den letzten Teil zu beobachten.',
			dataChart:
				'Datenpunkte mit dem blassen Graphen der k nächsten Nachbarn, nach Cluster eingefärbt.',
			embedChart:
				'Spektrale Einbettung: Eigenvektor 2 gegen Eigenvektor 3 des Graph-Laplace-Operators, Punkte nach Cluster eingefärbt, die Zentren als große Kreise.',
			ev2: 'Eigenvektor 2',
			ev3: 'Eigenvektor 3',
			left: 'Daten und Graph',
			right: 'Einbettung',
			components: 'Zusammenhangskomponenten des Graphen: {c}',
			eigen: 'Kleinste Eigenwerte des Graph-Laplace-Operators',
			eigenChart: 'Balkendiagramm der kleinsten Eigenwerte; die ersten {k} sind hervorgehoben.',
			eigenCaption:
				'So viele Eigenwerte nahe null, wie es gut getrennte Gruppen gibt (die ersten {k} sind hervorgehoben).',
			unassigned: 'Setz ein Zentrum, um die Punkte einzufärben.',
			algoLabel: 'Spektral (k = {k}, {nn} Nachbarn)'
		}
	};
	const L = $derived(text[lang]);
	const V = $derived(viewText[lang]);

	let centres = $state<Point[]>([]);
	let run = $state.raw<{ path: KMeansStep[]; key: string; X: number[][] } | null>(null);
	const stepper = new Stepper({ interval: 500 });
	$effect(() => () => stepper.pause());

	const k = $derived(Math.max(1, Math.min(settings.k, X.length)));
	const nn = $derived(settings.nNeighbors);
	const emb = $derived(spectralFor(X, nn));
	const algo = $derived(runModel('spectral', X, settings));
	const edges = $derived(graphEdges(emb.affinity));
	const nComponents = $derived(components(emb.affinity));

	/** Eigenvectors 2 and 3 as plane coordinates (0 where the graph is too small to have them). */
	const plane = $derived(
		X.map((_, i) => [emb.embedding[1]?.[i] ?? 0, emb.embedding[2]?.[i] ?? 0] as [number, number])
	);
	const extent = $derived.by(() => {
		const pad = (vals: number[]) => {
			const lo = Math.min(...vals);
			const hi = Math.max(...vals);
			const d = (hi - lo || 1) * 0.08;
			return [lo - d, hi + d] as [number, number];
		};
		return { x: pad(plane.map((p) => p[0])), y: pad(plane.map((p) => p[1])) };
	});

	const yours = $derived(centres.map((p) => [p.x, p.y]));
	const yourLabels = $derived(yours.length ? assignLabels(plane, yours) : null);

	// A run belongs to the data, k and neighbours it started from
	const runKey = $derived(`${nn}:${k}`);
	const live = $derived(run && run.key === runKey && run.X === X ? run : null);
	const step = $derived(live ? live.path[Math.min(stepper.index, live.path.length - 1)] : null);
	const finished = $derived(!!live && stepper.index >= live.path.length - 1);
	const phase = $derived(
		!step
			? ''
			: finished
				? L.phaseDone
				: step.phase === 'init'
					? L.phaseInit
					: step.phase === 'assign'
						? fill(L.phaseAssign, { k })
						: L.phaseUpdate
	);

	/** What both plots show; centres live in the embedding plane. */
	const shown = $derived.by(() => {
		if (mode === 'manual') return { centroids: yours, labels: yourLabels };
		if (step) {
			return {
				centroids: step.centroids.map((c) => [c[1] ?? 0, c[2] ?? 0]),
				labels: step.labels
			};
		}
		return { centroids: [], labels: algo.labels };
	});
	const unassigned = $derived(!!shown.labels && shown.labels.some((l) => l < 0));

	const yourScore = $derived(yourLabels ? scoreLabels(X, truth, yourLabels) : null);
	const algoScore = $derived(scoreLabels(X, truth, algo.labels));
	const stepScore = $derived(step && !unassigned ? scoreLabels(X, truth, step.labels) : null);

	function setCentres(next: Point[]) {
		centres = next.slice(0, K_MAX).map((p) => ({
			x: Number(p.x.toPrecision(4)),
			y: Number(p.y.toPrecision(4))
		}));
	}
	function runSteps() {
		const rows = spectralRows(emb, k);
		const path = kmeansPath(rows, kmeansPlusPlus(rows, k, createRng(0)));
		run = { path, key: runKey, X };
		stepper.load(path.length);
	}

	const metric = $derived(V[algoScore.kind]);
	const fmt2 = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 2) : '–');

	const eig = $derived(emb.values.slice(0, Math.min(K_MAX, emb.values.length)));
	const eigMax = $derived(Math.max(1e-9, ...eig));
	const EW = 220;
	const EH = 70;

	/** One path per weight: thousands of edges as two elements. */
	function edgePath(sx: (v: number) => number, sy: (v: number) => number, w: number) {
		let d = '';
		for (const e of edges) {
			if (e.w !== w) continue;
			d += `M${sx(X[e.i][0]).toFixed(1)},${sy(X[e.i][1]).toFixed(1)}L${sx(X[e.j][0]).toFixed(1)},${sy(X[e.j][1]).toFixed(1)}`;
		}
		return d;
	}

	let embedWidth = $state(0);
	const embedHeight = $derived(Math.max(120, Math.min(embedWidth || 300, 520)));
	const embedR = $derived(X.length > 300 ? 3.6 : 4.2);
</script>

<ViewLayout bind:mode {lang}>
	{#snippet controls()}
		{#if mode === 'model'}
			<div class="buttons">
				<Button variant="primary" onclick={runSteps}>{L.run}</Button>
			</div>
		{/if}
	{/snippet}
	{#snippet status()}
		{#if mode === 'model'}
			{#if live}<PlayControls {stepper} />{/if}
			<p class="phase" role="status">{live ? phase : L.idle}</p>
		{/if}
	{/snippet}
	{#snippet plot()}
		<div class="pair">
			<figure>
				<figcaption>{L.left}</figcaption>
				<ClusterPlot
					{X}
					labels={shown.labels}
					label={L.dataChart}
					maxHeight={420}
					pointClass={(i) => (shown.labels && shown.labels[i] < 0 ? 'unassigned' : '')}
				>
					{#snippet under({ x, y })}
						<path class="edges weak" d={edgePath(x, y, 0.5)} />
						<path class="edges strong" d={edgePath(x, y, 1)} />
					{/snippet}
				</ClusterPlot>
			</figure>
			<figure>
				<figcaption>{L.right}</figcaption>
				<div class="frame" bind:clientWidth={embedWidth}>
					<Chart
						label={L.embedChart}
						height={embedHeight}
						margin={{ top: 8, right: 8, bottom: 30, left: 26 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const size = Math.min(innerWidth, innerHeight)}
							{@const sx = scaleLinear().domain(extent.x).range([0, size])}
							{@const sy = scaleLinear().domain(extent.y).range([size, 0])}
							<rect class="bg" width={size} height={size} />
							<g class="pts">
								{#each plane as p, i (i)}
									{@const c = shown.labels ? shown.labels[i] : 0}
									<circle
										class="pt"
										class:unassigned={c < 0}
										cx={sx(p[0])}
										cy={sy(p[1])}
										r={embedR}
										style="--c: {shown.labels ? clusterColor(c) : 'var(--series-1)'}"
									/>
								{/each}
							</g>
							{#if mode === 'manual'}
								<DraggablePoints
									bind:points={() => centres, setCentres}
									xScale={sx}
									yScale={sy}
									innerWidth={size}
									innerHeight={size}
									radius={9}
									color="var(--ink)"
									addOnClick={centres.length < K_MAX}
									removable
									describe={(p) =>
										fill(L.centre, {
											n: centres.indexOf(p) + 1,
											x: fmt(lang, p.x, 3),
											y: fmt(lang, p.y, 3)
										})}
								/>
							{:else}
								{#each shown.centroids as c, i (i)}
									<circle
										class="centre"
										cx={sx(c[0])}
										cy={sy(c[1])}
										r="9"
										style="--c: {clusterColor(i)}"
									/>
								{/each}
							{/if}
							<text class="axis" x={size / 2} y={size + 22} text-anchor="middle">{L.ev2}</text>
							<text
								class="axis"
								transform="translate(-12,{size / 2}) rotate(-90)"
								text-anchor="middle">{L.ev3}</text
							>
						{/snippet}
					</Chart>
				</div>
			</figure>
		</div>
		{#if mode === 'manual'}
			<p class="hint">{centres.length ? fill(L.hint, { max: K_MAX }) : L.empty}</p>
		{/if}
	{/snippet}
	{#snippet readout()}
		<Scoreboard
			{metric}
			higherIsBetter
			yours={mode === 'model' && step ? (stepScore?.value ?? 0) : (yourScore?.value ?? 0)}
			yoursLabel={mode === 'model' && step ? t(lang, 'fit.current') : undefined}
			yoursColor={mode === 'model' && step ? 'var(--series-2)' : undefined}
			best={algoScore.value}
			bestLabel={fill(L.algoLabel, { k, nn })}
			matchedText={mode === 'model' ? '' : undefined}
			format={fmt2}
		/>
		<ScoreNote kind={algoScore.kind} {lang} />
		<p class="note strong">{fill(L.components, { c: nComponents })}</p>
		<div class="eigen">
			<span class="note">{L.eigen}</span>
			<svg viewBox="0 0 {EW} {EH + 14}" role="img" aria-label={fill(L.eigenChart, { k })}>
				{#each eig as v, i (i)}
					{@const h = (v / eigMax) * EH}
					{@const bw = EW / eig.length}
					<rect
						class="bar"
						class:on={i < k}
						x={i * bw + 3}
						y={EH - h}
						width={bw - 6}
						height={Math.max(h, 1.5)}
					/>
					<text class="tick" x={i * bw + bw / 2} y={EH + 11} text-anchor="middle">{i + 1}</text>
				{/each}
				<line class="base" x1="0" x2={EW} y1={EH} y2={EH} />
			</svg>
			<span class="note">{fill(L.eigenCaption, { k })}</span>
		</div>
	{/snippet}
</ViewLayout>

<style>
	.pair {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.75rem;
	}
	@media (max-width: 720px) {
		.pair {
			grid-template-columns: minmax(0, 1fr);
		}
	}
	figure {
		margin: 0;
		min-width: 0;
	}
	figcaption {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin-bottom: 0.25rem;
		text-align: center;
	}
	.frame {
		width: 100%;
		max-width: 420px;
		margin: 0 auto;
	}
	.edges {
		fill: none;
		stroke: var(--ink-2);
		stroke-linecap: round;
		pointer-events: none;
	}
	.edges.weak {
		stroke-width: 0.6;
		opacity: 0.12;
	}
	.edges.strong {
		stroke-width: 0.8;
		opacity: 0.3;
	}
	.bg {
		fill: var(--surface);
		stroke: var(--border);
	}
	.pts {
		pointer-events: none;
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 0.8;
		transition: fill 0.25s;
	}
	.pt.unassigned {
		fill: var(--surface);
		stroke: var(--ink-2);
	}
	.centre {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 2;
		transition:
			cx 0.4s,
			cy 0.4s;
	}
	.axis {
		fill: var(--ink-2);
		font-size: 11px;
	}
	.eigen {
		display: grid;
		gap: 0.25rem;
	}
	.eigen svg {
		width: 100%;
		max-width: 320px;
		height: auto;
	}
	.bar {
		fill: var(--border);
	}
	.bar.on {
		fill: var(--series-2);
	}
	.base {
		stroke: var(--border);
	}
	.tick {
		fill: var(--ink-2);
		font-size: 9px;
	}
</style>
