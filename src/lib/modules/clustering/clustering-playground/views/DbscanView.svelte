<!--
	DBSCAN in the playground. You: click a point; if it is a core point, a cluster grows from it
	through the ε-neighbourhoods of core points (border points join but do not spread). Algorithm:
	the expansion of dbscanEvents, batched into about 80 animation steps.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { fmt, t } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import { dbscanEvents, epsNeighborhoods, kDistances } from '#lib/ml/dbscan.ts';
	import Button from '#lib/ui/Button.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Chart from '#lib/viz/Chart.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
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
	import { dataRadius } from '../geometry.ts';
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

	type Kind = 'core' | 'border' | 'noise' | 'none';

	const text = {
		en: {
			hint: 'Click a point. If it is a core point (at least {min} points within ε, itself included), a cluster grows from it.',
			clear: 'Clear',
			run: 'Run step by step',
			again: 'Run again',
			grown: 'Grew cluster {n} from the point you clicked: {core} core, {border} border points.',
			alreadyIn: 'That point already belongs to cluster {n}. Click an unlabelled core point.',
			notCore:
				'Nothing grew: this point has only {m} of the {min} points needed within ε (itself included), so it is not a core point.',
			algoIdle:
				'This is the algorithm’s final result for the current ε and minimum samples. Run it step by step to watch the clusters grow.',
			algoRun:
				'Step {s} of {n}: clusters grow from core points; the circle is ε around the newest point.',
			algoDone: 'Done: the remaining points are noise.',
			clusters: 'Clusters: {v}',
			core: 'Core: {v}',
			border: 'Border: {v}',
			noise: 'Noise / unlabelled: {v}',
			legCore: 'core point',
			legBorder: 'border point',
			legNoise: 'noise',
			legOpen: 'not yet labelled',
			yoursLabel: 'Yours',
			algoLabel: 'Algorithm',
			kTitle: 'Sorted {k}-distances',
			kCaption:
				'Each point’s distance to its {k}-th nearest point (itself counts as the first), sorted. Points above the ε line are not core points.',
			kAxis: 'Points, sorted',
			kAxisY: 'Distance',
			kChart:
				'Sorted distance to the {k}-th nearest neighbour of every point with a horizontal line at ε.',
			chart:
				'Data points coloured by cluster: core points filled, border points as rings in the cluster colour, noise as grey crosses, points not yet labelled as grey rings; a circle shows the ε neighbourhood of one point.'
		},
		de: {
			hint: 'Klick auf einen Punkt. Ist er ein Kernpunkt (mindestens {min} Punkte innerhalb von ε, er selbst eingerechnet), wächst von ihm ein Cluster.',
			clear: 'Zurücksetzen',
			run: 'Schrittweise ausführen',
			again: 'Nochmal ausführen',
			grown: 'Cluster {n} wuchs von deinem Punkt aus: {core} Kernpunkte, {border} Randpunkte.',
			alreadyIn: 'Dieser Punkt gehört schon zu Cluster {n}. Klick einen unmarkierten Kernpunkt.',
			notCore:
				'Nichts gewachsen: Dieser Punkt hat nur {m} der nötigen {min} Punkte innerhalb von ε (er selbst eingerechnet), ist also kein Kernpunkt.',
			algoIdle:
				'Das ist das Endergebnis des Algorithmus für das aktuelle ε und die Mindestanzahl. Führ ihn schrittweise aus, um die Cluster wachsen zu sehen.',
			algoRun:
				'Schritt {s} von {n}: Cluster wachsen von Kernpunkten aus; der Kreis ist ε um den neuesten Punkt.',
			algoDone: 'Fertig: Die übrigen Punkte sind Rauschen.',
			clusters: 'Cluster: {v}',
			core: 'Kern: {v}',
			border: 'Rand: {v}',
			noise: 'Rauschen / unmarkiert: {v}',
			legCore: 'Kernpunkt',
			legBorder: 'Randpunkt',
			legNoise: 'Rauschen',
			legOpen: 'noch nicht markiert',
			yoursLabel: 'Deins',
			algoLabel: 'Algorithmus',
			kTitle: 'Sortierte {k}-Abstände',
			kCaption:
				'Abstand jedes Punkts zu seinem {k}-nächsten Punkt (er selbst zählt als erster), sortiert. Punkte über der ε-Linie sind keine Kernpunkte.',
			kAxis: 'Punkte, sortiert',
			kAxisY: 'Abstand',
			kChart:
				'Sortierter Abstand jedes Punkts zu seinem {k}-nächsten Nachbarn mit einer waagrechten Linie bei ε.',
			chart:
				'Datenpunkte, nach Cluster eingefärbt: Kernpunkte gefüllt, Randpunkte als Ringe in der Clusterfarbe, Rauschen als graue Kreuze, noch nicht markierte Punkte als graue Ringe; ein Kreis zeigt die ε-Umgebung eines Punkts.'
		}
	};
	const L = $derived(text[lang]);
	const V = $derived(viewText[lang]);

	const stepper = new Stepper({ interval: 120 });
	$effect(() => () => stepper.pause());

	const key = $derived(`${settings.eps}:${settings.minSamples}`);
	const hood = $derived(epsNeighborhoods(X, settings.eps));
	const isCore = $derived(hood.map((h) => h.length >= settings.minSamples));
	const algo = $derived(runModel('dbscan', X, settings));

	// ---- You: grow clusters by clicking ----
	type Grown = {
		X: number[][];
		key: string;
		labels: number[];
		kinds: Kind[];
		clusters: number;
		last: number | null;
		message: string;
	};
	const empty = (): Grown => ({
		X,
		key,
		labels: X.map(() => -1),
		kinds: X.map((): Kind => 'none'),
		clusters: 0,
		last: null,
		message: ''
	});
	let grownState = $state.raw<Grown | null>(null);
	// Clusters belong to the data and the ε / minimum samples they were grown with
	const grown = $derived(
		grownState && grownState.X === X && grownState.key === key ? grownState : empty()
	);

	function pick(px: number, py: number) {
		let best = -1;
		let bestD = 0.4 * 0.4;
		X.forEach((p, i) => {
			const d = (p[0] - px) ** 2 + (p[1] - py) ** 2;
			if (d <= bestD) {
				bestD = d;
				best = i;
			}
		});
		if (best < 0) return;
		const g = grown;
		const labels = g.labels.slice();
		const kinds = g.kinds.slice();
		let { clusters } = g;
		let message: string;
		if (labels[best] >= 0) {
			message = fill(L.alreadyIn, { n: labels[best] + 1 });
		} else if (!isCore[best]) {
			message = fill(L.notCore, { m: hood[best].length, min: settings.minSamples });
		} else {
			let core = 1;
			let border = 0;
			labels[best] = clusters;
			kinds[best] = 'core';
			const queue = [best];
			while (queue.length) {
				const p = queue.shift()!;
				for (const q of hood[p]) {
					if (labels[q] >= 0) continue;
					labels[q] = clusters;
					if (isCore[q]) {
						kinds[q] = 'core';
						core++;
						queue.push(q);
					} else {
						kinds[q] = 'border';
						border++;
					}
				}
			}
			message = fill(L.grown, { n: clusters + 1, core, border });
			clusters++;
		}
		grownState = { X, key, labels, kinds, clusters, last: best, message };
	}
	const clear = () => (grownState = null);

	// ---- Algorithm: replay the expansion events ----
	type Run = { X: number[][]; key: string; events: ReturnType<typeof dbscanEvents>; batch: number };
	let runState = $state.raw<Run | null>(null);
	const run = $derived(runState && runState.X === X && runState.key === key ? runState : null);
	const steps = $derived(run ? Math.ceil(run.events.length / run.batch) : 0);
	const count = $derived(
		run ? Math.min(run.events.length, run.batch * Math.min(stepper.index, steps)) : 0
	);
	const replay = $derived.by(() => {
		if (!run) return null;
		const labels = X.map(() => -1);
		const kinds = X.map((): Kind => 'none');
		for (let e = 0; e < count; e++) {
			const ev = run.events[e];
			labels[ev.index] = ev.label;
			kinds[ev.index] = ev.kind;
		}
		return { labels, kinds, last: count > 0 ? run.events[count - 1].index : null };
	});

	function startRun() {
		const events = dbscanEvents(X, settings.eps, settings.minSamples);
		const batch = Math.max(1, Math.ceil(events.length / 80));
		runState = { X, key, events, batch };
		stepper.load(Math.ceil(events.length / batch) + 1);
	}

	const shown = $derived.by(() => {
		if (mode === 'manual')
			return { labels: grown.labels, kinds: grown.kinds, last: grown.last, animating: false };
		if (replay) return { ...replay, animating: true };
		return { labels: algo.labels, kinds: algo.kinds, last: null, animating: false };
	});
	const finished = $derived(!!run && count >= run.events.length);

	const finiteOr0 = (v: number) => (Number.isFinite(v) ? v : 0);
	const yourScore = $derived(
		grown.clusters ? finiteOr0(scoreLabels(X, truth, grown.labels).value) : 0
	);
	const algoScore = $derived(scoreLabels(X, truth, algo.labels));
	const stepScore = $derived(replay ? finiteOr0(scoreLabels(X, truth, replay.labels).value) : 0);

	const stats = $derived.by(() => {
		const { labels, kinds } = shown;
		return {
			clusters: new Set(labels.filter((l) => l >= 0)).size,
			core: kinds.filter((k) => k === 'core').length,
			border: kinds.filter((k) => k === 'border').length,
			noise: labels.filter((l) => l < 0).length
		};
	});

	const neighbours = $derived(shown.last === null ? [] : hood[shown.last]);

	// ---- k-distance chart ----
	const kd = $derived(
		kDistances(X, settings.minSamples)
			.sort((a, b) => b - a)
			.map((d, i) => ({ x: i, y: d }))
	);
	const kMax = $derived(Math.max(settings.eps, kd[0]?.y ?? 1) * 1.08);

	const metric = $derived(V[algoScore.kind]);
	const fmt2 = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 2) : '–');
	const eps2 = (v: number) => fmt(lang, v, 2);
</script>

{#snippet cross(cx: number, cy: number)}
	<path
		class="cross"
		d="M{cx - 3.5},{cy - 3.5}L{cx + 3.5},{cy + 3.5}M{cx - 3.5},{cy + 3.5}L{cx + 3.5},{cy - 3.5}"
	/>
{/snippet}

<ViewLayout bind:mode {lang}>
	{#snippet controls()}
		<div class="buttons">
			{#if mode === 'model'}
				<Button variant="primary" onclick={startRun}>{run ? L.again : L.run}</Button>
			{:else}
				<Button onclick={clear} disabled={!grown.clusters && grown.last === null}>{L.clear}</Button>
			{/if}
		</div>
	{/snippet}
	{#snippet status()}
		{#if mode === 'model' && run}<PlayControls {stepper} />{/if}
		<p class="phase" role="status">
			{#if mode === 'manual'}
				{grown.message}
			{:else if !run}
				{L.algoIdle}
			{:else if finished}
				{L.algoDone}
			{:else}
				{fill(L.algoRun, { s: stepper.index, n: steps })}
			{/if}
		</p>
	{/snippet}
	{#snippet plot()}
		<ClusterPlot
			{X}
			labels={shown.labels}
			label={L.chart}
			onpick={mode === 'manual' ? pick : undefined}
			pointClass={(i) =>
				shown.kinds[i] === 'border'
					? 'hollow'
					: shown.kinds[i] === 'noise'
						? 'hidden'
						: shown.kinds[i] === 'none'
							? 'unassigned'
							: ''}
		>
			{#snippet under({ x, y })}
				{#if shown.last !== null}
					<circle
						class="eps"
						cx={x(X[shown.last][0])}
						cy={y(X[shown.last][1])}
						r={dataRadius(settings.eps, x)}
					/>
				{/if}
			{/snippet}
			{#snippet over({ x, y })}
				{#each X as p, i (i)}
					{#if shown.kinds[i] === 'noise'}{@render cross(x(p[0]), y(p[1]))}{/if}
				{/each}
				{#each neighbours as j (j)}
					<circle class="nb" cx={x(X[j][0])} cy={y(X[j][1])} r="6.5" />
				{/each}
				{#if shown.last !== null}
					<circle
						class="last"
						cx={x(X[shown.last][0])}
						cy={y(X[shown.last][1])}
						r="8"
						style="--c: {clusterColor(shown.labels[shown.last])}"
					/>
				{/if}
			{/snippet}
		</ClusterPlot>
		<ul class="legend">
			<li>
				<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
					><circle class="lg" r="5" /></svg
				>{L.legCore}
			</li>
			<li>
				<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
					><circle class="lg hollow" r="5" /></svg
				>{L.legBorder}
			</li>
			{#if mode === 'model'}
				<li>
					<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true">
						{@render cross(0, 0)}
					</svg>{L.legNoise}
				</li>
			{/if}
			{#if shown.kinds.includes('none')}
				<li>
					<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
						><circle class="lg open" r="4" /></svg
					>{L.legOpen}
				</li>
			{/if}
		</ul>
		{#if mode === 'manual'}
			<p class="hint">{fill(L.hint, { min: settings.minSamples })}</p>
		{/if}
	{/snippet}
	{#snippet readout()}
		<Scoreboard
			{metric}
			higherIsBetter
			yours={mode === 'model' && run ? stepScore : yourScore}
			yoursLabel={mode === 'model' && run ? t(lang, 'fit.current') : undefined}
			yoursColor={mode === 'model' && run ? 'var(--series-2)' : undefined}
			best={algoScore.value}
			bestLabel={L.algoLabel}
			matchedText={mode === 'model' ? '' : undefined}
			format={fmt2}
		/>
		<ScoreNote kind={algoScore.kind} {lang} />
		<p class="note counts">
			<span>{fill(L.clusters, { v: stats.clusters })}</span>
			<span>{fill(L.core, { v: stats.core })}</span>
			<span>{fill(L.border, { v: stats.border })}</span>
			<span>{fill(L.noise, { v: stats.noise })}</span>
		</p>
		<div class="kd">
			<strong class="note strong">{fill(L.kTitle, { k: settings.minSamples })}</strong>
			<Chart
				height={150}
				margin={{ top: 8, right: 8, bottom: 40, left: 36 }}
				label={fill(L.kChart, { k: settings.minSamples })}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const xs = scaleLinear()
						.domain([0, Math.max(1, kd.length - 1)])
						.range([0, innerWidth])}
					{@const ys = scaleLinear().domain([0, kMax]).range([innerHeight, 0]).nice()}
					<AxisY scale={ys} {innerWidth} ticks={4} format={eps2} />
					<AxisX scale={xs} {innerHeight} ticks={4} label={L.kAxis} />
					<Line points={kd} xScale={xs} yScale={ys} />
					<RuleY
						value={settings.eps}
						yScale={ys}
						{innerWidth}
						color="var(--series-2)"
						label="ε"
						labelAnchor="end"
					/>
				{/snippet}
			</Chart>
			<p class="note">{fill(L.kCaption, { k: settings.minSamples })}</p>
		</div>
	{/snippet}
</ViewLayout>

<style>
	.cross {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.6;
		stroke-linecap: round;
		pointer-events: none;
	}
	.legend {
		list-style: none;
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1rem;
		margin: 0.25rem 0 0;
		padding: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.legend li {
		display: inline-flex;
		align-items: center;
		gap: 0.35rem;
	}
	.lg {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.lg.hollow {
		fill: var(--surface);
		stroke: var(--series-1);
		stroke-width: 2;
	}
	.lg.open {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 1.2;
	}
	.eps {
		fill: var(--series-2);
		fill-opacity: 0.1;
		stroke: var(--series-2);
		stroke-width: 1.5;
		stroke-dasharray: 5 4;
		pointer-events: none;
	}
	.nb {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.2;
		pointer-events: none;
	}
	.last {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2.5;
		pointer-events: none;
	}
	.counts {
		display: flex;
		flex-wrap: wrap;
		gap: 0.1rem 1rem;
	}
	.kd {
		display: grid;
		gap: 0.25rem;
	}
</style>
