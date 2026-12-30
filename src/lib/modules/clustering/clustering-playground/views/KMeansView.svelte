<!--
	K-Means in the playground. You: click to add centres, drag them, double-click to remove; every
	point joins its nearest centre. Algorithm: Lloyd's algorithm from your centres or from random
	ones, one step at a time (assign, move, repeat) or played to the end. The start centres can be
	dragged before the run, and dragging a centre during the run restarts it from there.
-->
<script lang="ts">
	import { fmt, t } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import { assignLabels, inertia, kmeansPath } from '#lib/ml/kmeans.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Button from '#lib/ui/Button.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import ClusterPlot from '../ClusterPlot.svelte';
	import ScoreNote from '../ScoreNote.svelte';
	import ViewLayout from '../ViewLayout.svelte';
	import {
		clusterColor,
		K_MAX,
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
			hint: 'Click to add a centre (up to {max}), drag to move, double-click to remove. Every point joins its nearest centre.',
			empty: 'Click into the plot to place your first centre.',
			centre: 'Centre {n} at {x}, {y}',
			fromYours: 'Start from your centres',
			random: 'Random start (k = {k})',
			restarts: 'Best of 10 k-means++ starts (k = {k})',
			bestShort: 'Best of 10 starts (k = {k})',
			startYours:
				'Start: your centres, no point assigned yet. Drag them if you like, then take the first step.',
			startRandom:
				'Start: {k} centres on randomly chosen points, no point assigned yet. Drag them if you like, then take the first step.',
			startMoved: 'Restarted from where you dragged the centres. Take the next step.',
			nextAssign: 'Next: assign points',
			nextUpdate: 'Next: move centres',
			converged: 'Converged',
			phaseAssign: 'Every point joined its nearest centre.',
			phaseUpdate: 'Every centre moved to the mean of its points.',
			phaseDone: 'Nothing changes any more: converged after {n} moves.',
			dragHint:
				'Drag a centre at any time to restart from there; on the start screen you can also click to add and double-click to remove centres.',
			restartsNote:
				'Ten runs from spread-out random starts; the one with the lowest inertia is shown. Pick a start above to step through a run yourself.',
			inertia: 'Inertia (sum of squared distances to the centres): {v}',
			chart: 'Data points coloured by their nearest centre, with the centres as large circles.'
		},
		de: {
			hint: 'Klick, um ein Zentrum zu setzen (bis zu {max}), zieh zum Verschieben, Doppelklick zum Entfernen. Jeder Punkt gehört zum nächsten Zentrum.',
			empty: 'Klick in die Grafik, um dein erstes Zentrum zu setzen.',
			centre: 'Zentrum {n} bei {x}, {y}',
			fromYours: 'Von deinen Zentren starten',
			random: 'Zufälliger Start (k = {k})',
			restarts: 'Beste von 10 k-means++-Starts (k = {k})',
			bestShort: 'Beste von 10 Starts (k = {k})',
			startYours:
				'Start: deine Zentren, noch kein Punkt zugeordnet. Zieh sie, wenn du willst, und mach dann den ersten Schritt.',
			startRandom:
				'Start: {k} Zentren auf zufällig gewählten Punkten, noch kein Punkt zugeordnet. Zieh sie, wenn du willst, und mach dann den ersten Schritt.',
			startMoved: 'Neu gestartet, wo du die Zentren hingezogen hast. Mach den nächsten Schritt.',
			nextAssign: 'Weiter: Punkte zuordnen',
			nextUpdate: 'Weiter: Zentren verschieben',
			converged: 'Konvergiert',
			phaseAssign: 'Jeder Punkt hat sich dem nächsten Zentrum angeschlossen.',
			phaseUpdate: 'Jedes Zentrum ist auf den Mittelwert seiner Punkte gewandert.',
			phaseDone: 'Nichts ändert sich mehr: konvergiert nach {n} Verschiebungen.',
			dragHint:
				'Zieh jederzeit ein Zentrum, um von dort neu zu starten; auf dem Startbild kannst du auch per Klick Zentren hinzufügen und per Doppelklick entfernen.',
			restartsNote:
				'Zehn Läufe von verstreuten zufälligen Starts; der mit der kleinsten Inertia wird gezeigt. Wähl oben einen Start, um selbst Schritt für Schritt durchzugehen.',
			inertia: 'Inertia (Summe der quadrierten Abstände zu den Zentren): {v}',
			chart:
				'Datenpunkte, eingefärbt nach dem nächsten Zentrum, mit den Zentren als großen Kreisen.'
		}
	};
	const L = $derived(text[lang]);
	const V = $derived(viewText[lang]);

	/** Your centres (You mode). */
	let centres = $state<Point[]>([]);
	/** Start centres of the Lloyd run (Algorithm mode) and where they came from. */
	let start = $state<Point[]>([]);
	let source = $state<'yours' | 'random' | 'moved'>('yours');
	let showBest = $state(false);
	let randomSeed = 1;
	const stepper = new Stepper({ interval: 700 });
	$effect(() => () => stepper.pause());

	const toXY = (ps: Point[]) => ps.map((p) => [p.x, p.y]);
	const round = (p: Point): Point => ({ x: Number(p.x.toFixed(2)), y: Number(p.y.toFixed(2)) });
	const yours = $derived(toXY(centres));
	const yourLabels = $derived(yours.length ? assignLabels(X, yours) : null);
	const algo = $derived(runModel('kmeans', X, settings));

	const path = $derived(start.length ? kmeansPath(X, toXY(start)) : []);
	// A new start (or new data) begins at its first state, paused
	$effect(() => {
		stepper.load(path.length, { play: false });
	});
	const lloyd = $derived(mode === 'model' && !showBest && path.length > 0);
	const index = $derived(Math.min(stepper.index, Math.max(0, path.length - 1)));
	const step = $derived(lloyd ? path[index] : null);
	const finished = $derived(lloyd && index >= path.length - 1);

	function randomStart(): Point[] {
		const rng = createRng(randomSeed++);
		const k = Math.max(1, Math.min(settings.k, X.length));
		const picks: number[] = [];
		while (picks.length < k) {
			const i = Math.floor(rng.next() * X.length);
			if (!picks.includes(i)) picks.push(i);
		}
		return picks.map((i) => ({ x: X[i][0], y: X[i][1] }));
	}
	function useYours() {
		if (!centres.length) return;
		start = centres.map((p) => ({ ...p }));
		source = 'yours';
		showBest = false;
	}
	function useRandom() {
		start = randomStart();
		source = 'random';
		showBest = false;
	}
	// Entering Algorithm mode for the first time: start from your centres, or randomly
	$effect(() => {
		if (mode === 'model' && !start.length && !showBest) {
			if (centres.length) useYours();
			else useRandom();
		}
	});

	/** Centres shown in Algorithm mode as draggable handles: the current step's. */
	const handles = $derived(step ? step.centroids.map(([x, y]) => ({ x, y })) : []);
	function setHandles(next: Point[]) {
		const moved = next.slice(0, K_MAX).map(round);
		// On the start screen, adding/removing/dragging edits the start; later, a drag restarts from there
		if (index > 0) source = 'moved';
		start = moved;
	}

	/** What the plot shows. */
	const shown = $derived.by(() => {
		if (mode === 'manual') return { centroids: yours, labels: yourLabels };
		if (step) return { centroids: step.centroids, labels: step.labels };
		return { centroids: algo.centroids, labels: algo.labels };
	});
	const unassigned = $derived(!!shown.labels && shown.labels.some((l) => l < 0));

	const yourScore = $derived(yourLabels ? scoreLabels(X, truth, yourLabels) : null);
	const algoScore = $derived(scoreLabels(X, truth, algo.labels));
	const stepScore = $derived(step && !unassigned ? scoreLabels(X, truth, step.labels) : null);

	const moves = $derived(path.slice(0, index + 1).filter((s) => s.phase === 'update').length);
	const phase = $derived.by(() => {
		if (!step) return '';
		if (finished) return fill(L.phaseDone, { n: moves });
		if (step.phase === 'init')
			return source === 'random'
				? fill(L.startRandom, { k: start.length })
				: source === 'moved'
					? L.startMoved
					: L.startYours;
		return step.phase === 'assign' ? L.phaseAssign : L.phaseUpdate;
	});
	const nextLabel = $derived(
		finished ? L.converged : step?.phase === 'assign' ? L.nextUpdate : L.nextAssign
	);

	/** Earlier centre positions of the Lloyd run, one trail per centre. */
	const trail = $derived.by(() => {
		if (!step) return [];
		const states = path.slice(0, index + 1);
		return step.centroids.map((_, c) => states.map((s) => s.centroids[c]));
	});

	function setCentres(next: Point[]) {
		centres = next.slice(0, K_MAX).map(round);
	}
	const metric = $derived(V[algoScore.kind]);
	const fmt2 = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 2) : '–');
	const shownInertia = $derived(
		shown.centroids.length && !unassigned
			? inertia(X, shown.centroids, shown.labels ?? undefined)
			: NaN
	);
</script>

<ViewLayout bind:mode {lang}>
	{#snippet controls()}
		{#if mode === 'model'}
			<div class="buttons">
				<Button onclick={useYours} disabled={!centres.length}>{L.fromYours}</Button>
				<Button onclick={useRandom}>{fill(L.random, { k: settings.k })}</Button>
				<Button onclick={() => ((showBest = true), stepper.pause())}
					>{fill(L.restarts, { k: settings.k })}</Button
				>
			</div>
		{/if}
	{/snippet}
	{#snippet status()}
		{#if mode === 'model'}
			{#if lloyd}
				<div class="buttons">
					<Button variant="primary" onclick={() => stepper.step(1)} disabled={finished}
						>{nextLabel}</Button
					>
				</div>
				<PlayControls {stepper} />
			{/if}
			<p class="phase" role="status">{lloyd ? phase : L.restartsNote}</p>
		{/if}
	{/snippet}
	{#snippet plot()}
		<ClusterPlot
			{X}
			labels={shown.labels}
			label={L.chart}
			pointClass={(i) => (shown.labels && shown.labels[i] < 0 ? 'unassigned' : '')}
		>
			{#snippet over({ x, y, innerWidth, innerHeight })}
				{#each trail as pts, c (c)}
					<polyline
						class="trail"
						points={pts.map((p) => `${x(p[0])},${y(p[1])}`).join(' ')}
						style="--c: {clusterColor(c)}"
					/>
				{/each}
				{#if mode === 'manual'}
					<DraggablePoints
						bind:points={() => centres, setCentres}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						stepX={0.05}
						stepY={0.05}
						radius={9}
						color="var(--ink)"
						addOnClick={centres.length < K_MAX}
						removable
						describe={(p) =>
							fill(L.centre, {
								n: centres.indexOf(p) + 1,
								x: fmt(lang, p.x, 1),
								y: fmt(lang, p.y, 1)
							})}
					/>
				{:else if lloyd}
					{#each shown.centroids as c, i (i)}
						<circle class="halo" cx={x(c[0])} cy={y(c[1])} r="13" style="--c: {clusterColor(i)}" />
					{/each}
					<DraggablePoints
						bind:points={() => handles, setHandles}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						stepX={0.05}
						stepY={0.05}
						radius={9}
						color="var(--ink)"
						addOnClick={index === 0 && handles.length < K_MAX}
						removable={index === 0 && handles.length > 1}
						describe={(p) =>
							fill(L.centre, {
								n: handles.indexOf(p) + 1,
								x: fmt(lang, p.x, 1),
								y: fmt(lang, p.y, 1)
							})}
					/>
				{:else}
					{#each shown.centroids as c, i (i)}
						<circle class="centre" cx={x(c[0])} cy={y(c[1])} r="9" style="--c: {clusterColor(i)}" />
					{/each}
				{/if}
			{/snippet}
		</ClusterPlot>
		{#if mode === 'manual'}
			<p class="hint">{centres.length ? fill(L.hint, { max: K_MAX }) : L.empty}</p>
		{:else if lloyd}
			<p class="hint">{L.dragHint}</p>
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
			bestLabel={fill(L.bestShort, { k: settings.k })}
			matchedText={mode === 'model' ? '' : undefined}
			format={fmt2}
		/>
		<ScoreNote kind={algoScore.kind} {lang} />
		{#if Number.isFinite(shownInertia)}
			<p class="note">{fill(L.inertia, { v: fmt(lang, shownInertia, 1) })}</p>
		{/if}
	{/snippet}
</ViewLayout>

<style>
	.trail {
		fill: none;
		stroke: var(--c);
		stroke-width: 2;
		stroke-dasharray: 4 3;
	}
	.halo {
		fill: none;
		stroke: var(--c);
		stroke-width: 4;
		pointer-events: none;
	}
	.centre {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 2;
		transition:
			cx 0.4s,
			cy 0.4s;
	}
</style>
