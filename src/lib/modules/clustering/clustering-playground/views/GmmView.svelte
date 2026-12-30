<!--
	Gaussian mixture in the playground. You: click to add round Gaussians, drag their centres,
	double-click to remove. Algorithm: EM step by step from your components, or the library fit
	with the shared k (k-means start). Points are faded where the assignment is uncertain.
-->
<script lang="ts">
	import { fmt, t } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import {
		emPath,
		meanLogLikelihood,
		predictComponent,
		responsibilities,
		type Mixture
	} from '#lib/ml/gmm.ts';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Button from '#lib/ui/Button.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import ClusterPlot from '../ClusterPlot.svelte';
	import ScoreNote from '../ScoreNote.svelte';
	import ViewLayout from '../ViewLayout.svelte';
	import { ellipsePath } from '../geometry.ts';
	import {
		clusterColor,
		ellipseOf,
		K_MAX,
		runModel,
		scoreLabels,
		type FitMode,
		type Settings
	} from '../playground.ts';
	import { fill, viewText } from '../viewText.ts';

	let {
		mode = $bindable('manual'),
		radius = $bindable(0.8),
		X,
		truth,
		settings,
		lang
	}: {
		mode?: FitMode;
		/** Start radius of your components (You mode). */
		radius?: number;
		X: number[][];
		truth: number[] | null;
		settings: Settings;
		lang: Lang;
	} = $props();

	const text = {
		en: {
			hint: 'Click to add a Gaussian (up to {max}), drag its centre, double-click to remove. Each starts round with the start radius; the ellipse is its 2σ contour. Faded points belong to no component with certainty.',
			empty: 'Click into the plot to place your first Gaussian.',
			component: 'Component {n} at {x}, {y}',
			radius: 'Start radius (σ)',
			fromYours: 'EM from your components',
			fit: 'Algorithm’s fit (k = {k}, k-means start)',
			needComponents: 'Place at least one Gaussian in “You” mode first.',
			start: 'Start: your components, before the first EM step.',
			stepLine: 'E-step + M-step {i}: mean log-likelihood {v}',
			done: 'Converged after {i} steps: mean log-likelihood {v}',
			fitNote:
				'EM from a k-means start, run until the log-likelihood stops changing; full covariances.',
			ll: 'Mean log-likelihood of what is shown: {v}',
			chart:
				'Data points coloured by their most likely Gaussian component, with each component’s 2σ ellipse and centre.'
		},
		de: {
			hint: 'Klick, um eine Gauß-Komponente zu setzen (bis zu {max}), zieh ihr Zentrum, Doppelklick zum Entfernen. Jede startet rund mit dem Startradius; die Ellipse ist ihre 2σ-Kontur. Verblasste Punkte gehören zu keiner Komponente sicher.',
			empty: 'Klick in die Grafik, um deine erste Gauß-Komponente zu setzen.',
			component: 'Komponente {n} bei {x}, {y}',
			radius: 'Startradius (σ)',
			fromYours: 'EM von deinen Komponenten',
			fit: 'Fit des Algorithmus (k = {k}, k-means-Start)',
			needComponents: 'Setz zuerst im Modus „Du“ mindestens eine Gauß-Komponente.',
			start: 'Start: deine Komponenten, vor dem ersten EM-Schritt.',
			stepLine: 'E-Schritt + M-Schritt {i}: mittlere Log-Likelihood {v}',
			done: 'Nach {i} Schritten konvergiert: mittlere Log-Likelihood {v}',
			fitNote:
				'EM von einem k-means-Start, bis sich die Log-Likelihood nicht mehr ändert; volle Kovarianzen.',
			ll: 'Mittlere Log-Likelihood des Gezeigten: {v}',
			chart:
				'Datenpunkte, eingefärbt nach der wahrscheinlichsten Gauß-Komponente, mit der 2σ-Ellipse und dem Zentrum jeder Komponente.'
		}
	};
	const L = $derived(text[lang]);
	const V = $derived(viewText[lang]);

	let centres = $state<Point[]>([]);
	let run = $state.raw<{ kind: 'em'; path: Mixture[]; start: string } | { kind: 'fit' }>({
		kind: 'fit'
	});
	const stepper = new Stepper({ interval: 250 });
	$effect(() => () => stepper.pause());

	const yours = $derived<Mixture>(
		centres.map((p) => ({
			weight: 1 / centres.length,
			mean: [p.x, p.y],
			cov: [
				[radius * radius, 0],
				[0, radius * radius]
			]
		}))
	);
	const startKey = $derived(JSON.stringify([yours, X.length]));
	const yourLabels = $derived(yours.length ? predictComponent(X, yours) : null);
	const algo = $derived(runModel('gmm', X, settings));

	// An EM run belongs to the components (and data) it started from
	const em = $derived(run.kind === 'em' && run.start === startKey ? run : null);
	const stepIndex = $derived(em ? Math.min(stepper.index, em.path.length - 1) : 0);

	/** The mixture the plot shows. */
	const shown = $derived<Mixture>(
		mode === 'manual' ? yours : em ? em.path[stepIndex] : algo.mixture
	);
	const labels = $derived(
		mode === 'manual' ? yourLabels : em ? predictComponent(X, shown) : algo.labels
	);
	const resp = $derived(shown.length ? responsibilities(X, shown) : null);
	const ellipses = $derived(shown.map(ellipseOf));

	const yourScore = $derived(yourLabels ? scoreLabels(X, truth, yourLabels) : null);
	const algoScore = $derived(scoreLabels(X, truth, algo.labels));
	const stepScore = $derived(em && labels ? scoreLabels(X, truth, labels) : null);
	const shownLl = $derived(shown.length ? meanLogLikelihood(X, shown) : NaN);

	const finished = $derived(!!em && stepper.index >= em.path.length - 1);
	const phase = $derived(
		!em
			? ''
			: stepIndex === 0
				? L.start
				: fill(finished ? L.done : L.stepLine, { i: stepIndex, v: fmt(lang, shownLl, 3) })
	);

	function pointClass(i: number) {
		const m = resp ? Math.max(...resp[i]) : 1;
		return m < 0.6 ? 'faded' : m < 0.9 ? 'border' : '';
	}

	function setCentres(next: Point[]) {
		centres = next.slice(0, K_MAX).map((p) => ({
			x: Number(p.x.toFixed(2)),
			y: Number(p.y.toFixed(2))
		}));
	}
	function runEm() {
		if (!yours.length) return;
		const path = emPath(X, yours, { maxIter: 200 });
		run = { kind: 'em', path, start: startKey };
		stepper.load(path.length);
	}
	function showFit() {
		stepper.pause();
		run = { kind: 'fit' };
	}
	const metric = $derived(V[algoScore.kind]);
	const fmt2 = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 2) : '–');
</script>

<ViewLayout bind:mode {lang}>
	{#snippet controls()}
		{#if mode === 'manual'}
			<Slider label={L.radius} bind:value={radius} min={0.3} max={2} step={0.1} format={fmt2} />
		{:else}
			<div class="buttons">
				<Button variant="primary" onclick={runEm} disabled={!yours.length}>{L.fromYours}</Button>
				<Button onclick={showFit}>{fill(L.fit, { k: settings.k })}</Button>
			</div>
		{/if}
	{/snippet}
	{#snippet status()}
		{#if mode === 'model'}
			{#if em}<PlayControls {stepper} />{/if}
			<p class="phase" role="status">
				{#if em}{phase}{:else}{L.fitNote}{#if !yours.length}
						{L.needComponents}{/if}{/if}
			</p>
		{/if}
	{/snippet}
	{#snippet plot()}
		<ClusterPlot {X} {labels} label={L.chart} {pointClass}>
			{#snippet under({ x, y })}
				{#each ellipses as e, i (i)}
					<path class="ellipse" d={ellipsePath(e, x, y, 2)} style="--c: {clusterColor(i)}" />
				{/each}
			{/snippet}
			{#snippet over({ x, y, innerWidth, innerHeight })}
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
							fill(L.component, {
								n: centres.indexOf(p) + 1,
								x: fmt(lang, p.x, 1),
								y: fmt(lang, p.y, 1)
							})}
					/>
				{:else}
					{#each shown as g, i (i)}
						<circle
							class="centre"
							cx={x(g.mean[0])}
							cy={y(g.mean[1])}
							r="7"
							style="--c: {clusterColor(i)}"
						/>
					{/each}
				{/if}
			{/snippet}
		</ClusterPlot>
		{#if mode === 'manual'}
			<p class="hint">{centres.length ? fill(L.hint, { max: K_MAX }) : L.empty}</p>
		{/if}
	{/snippet}
	{#snippet readout()}
		<Scoreboard
			{metric}
			higherIsBetter
			yours={mode === 'model' && em ? (stepScore?.value ?? 0) : (yourScore?.value ?? 0)}
			yoursLabel={mode === 'model' && em ? t(lang, 'fit.current') : undefined}
			yoursColor={mode === 'model' && em ? 'var(--series-2)' : undefined}
			best={algoScore.value}
			bestLabel={fill(L.fit, { k: settings.k })}
			matchedText={mode === 'model' ? '' : undefined}
			format={fmt2}
		/>
		<ScoreNote kind={algoScore.kind} {lang} />
		{#if Number.isFinite(shownLl)}
			<p class="note">{fill(L.ll, { v: fmt(lang, shownLl, 3) })}</p>
		{/if}
	{/snippet}
</ViewLayout>

<style>
	.ellipse {
		fill: var(--c);
		fill-opacity: 0.12;
		stroke: var(--c);
		stroke-width: 2;
		pointer-events: none;
	}
	.centre {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 2;
		pointer-events: none;
	}
</style>
