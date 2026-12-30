<!--
	Mean shift in the playground. You: click to drop a window of radius = bandwidth; it climbs to
	the mean of the points inside it until it stops. Peaks of your windows are merged like
	sklearn does and every point joins the nearest peak. Algorithm: every point is a seed; all
	windows climb together, then close peaks are merged.
-->
<script lang="ts">
	import { fmt } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import { nearestCentroid, sqDistance } from '#lib/ml/kmeans.ts';
	import { climb, climbFrames, estimateBandwidth, mergePeaks } from '#lib/ml/meanShift.ts';
	import Button from '#lib/ui/Button.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import ClusterPlot from '../ClusterPlot.svelte';
	import ScoreNote from '../ScoreNote.svelte';
	import ViewLayout from '../ViewLayout.svelte';
	import { dataRadius } from '../geometry.ts';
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
			hint: 'Click to drop a window (up to {max}). It moves to the mean of the points inside it, again and again, until it stops on a density peak.',
			empty: 'Click into the plot to drop your first window.',
			clear: 'Clear',
			run: 'Run step by step',
			phaseIdle: 'Every point is a seed: its window climbs uphill. Run it to watch all of them.',
			phaseClimb: 'Every window moves to the mean of its points ({n} still moving).',
			phaseDone: 'All windows have stopped. Peaks closer than the bandwidth are merged into one.',
			peaks: 'Peaks found: {n}',
			yourPeaks: 'Your windows ended on {n} peak(s).',
			waiting: 'Waiting for your windows to stop.',
			suggestion:
				'scikit-learn’s estimate_bandwidth suggests {v} for this data (quantile 0.3). Too small: many tiny clusters; too large: everything merges.',
			algorithm: 'Algorithm (every point a seed)',
			chart:
				'Data points with mean-shift windows (circles) of the chosen bandwidth climbing to density peaks, points coloured by the peak they belong to.'
		},
		de: {
			hint: 'Klick, um ein Fenster abzulegen (bis zu {max}). Es springt immer wieder zum Mittelwert der Punkte in seinem Inneren, bis es auf einem Dichtegipfel stehen bleibt.',
			empty: 'Klick in die Grafik, um dein erstes Fenster abzulegen.',
			clear: 'Leeren',
			run: 'Schrittweise starten',
			phaseIdle:
				'Jeder Punkt ist ein Startpunkt: sein Fenster klettert bergauf. Starte den Lauf, um alle zu sehen.',
			phaseClimb: 'Jedes Fenster springt zum Mittelwert seiner Punkte ({n} bewegen sich noch).',
			phaseDone:
				'Alle Fenster stehen still. Gipfel, die näher als die Bandbreite beieinander liegen, werden zu einem zusammengefasst.',
			peaks: 'Gefundene Gipfel: {n}',
			yourPeaks: 'Deine Fenster enden auf {n} Gipfel(n).',
			waiting: 'Warte, bis deine Fenster stehen bleiben.',
			suggestion:
				'estimate_bandwidth von scikit-learn schlägt {v} für diese Daten vor (Quantil 0,3). Zu klein: viele winzige Cluster; zu groß: alles verschmilzt.',
			algorithm: 'Algorithmus (jeder Punkt ein Startpunkt)',
			chart:
				'Datenpunkte mit Mean-Shift-Fenstern (Kreise) der gewählten Bandbreite, die zu Dichtegipfeln klettern; Punkte nach ihrem Gipfel eingefärbt.'
		}
	};
	const L = $derived(text[lang]);
	const V = $derived(viewText[lang]);
	const MAX_WINDOWS = 12;
	const FRAME_MS = 250;

	const bw = $derived(settings.bandwidth);

	// You: windows with the clock tick at which they were dropped
	let windows = $state<{ x: number; y: number; t0: number }[]>([]);
	let clock = $state(0);
	let timer: ReturnType<typeof setInterval> | undefined;
	const stopClock = () => {
		clearInterval(timer);
		timer = undefined;
	};
	$effect(() => stopClock);

	const climbs = $derived(windows.map((w) => climb(X, [w.x, w.y], bw)));
	const pos = $derived(
		windows
			.map((w, i) => Math.min(clock - w.t0, climbs[i].path.length - 1))
			.map((p) => Math.max(0, p))
	);
	const allDone = $derived(windows.every((_, i) => pos[i] >= climbs[i].path.length - 1));
	$effect(() => {
		if (allDone) stopClock();
	});

	function drop(x: number, y: number) {
		if (windows.length >= MAX_WINDOWS) return;
		const reduce =
			typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;
		windows.push({ x: Number(x.toFixed(2)), y: Number(y.toFixed(2)), t0: clock });
		if (reduce) {
			clock += 1000;
		} else if (!timer) {
			timer = setInterval(() => clock++, FRAME_MS);
		}
	}
	function clear() {
		stopClock();
		windows = [];
	}

	const peaks = $derived(
		windows.length && allDone ? mergePeaks(climbs, bw).centers : ([] as number[][])
	);
	const yourLabels = $derived(peaks.length ? X.map((p) => nearestCentroid(p, peaks)) : null);
	const yourScore = $derived(yourLabels ? scoreLabels(X, truth, yourLabels) : null);

	// Algorithm
	const algo = $derived(runModel('meanshift', X, settings));
	const algoScore = $derived(scoreLabels(X, truth, algo.labels));
	const stepper = new Stepper({ interval: 200 });
	$effect(() => () => stepper.pause());
	let run = $state.raw<{ X: number[][]; bw: number; frames: number[][][] } | null>(null);
	const active = $derived(run && run.X === X && run.bw === bw ? run : null);
	const frame = $derived(
		active ? active.frames[Math.min(stepper.index, active.frames.length - 1)] : null
	);
	const climbing = $derived(!!active && stepper.index < active.frames.length - 1);
	const featured = $derived.by(() => {
		let best = 0;
		algo.climbs.forEach((c, i) => {
			if (c.path.length > algo.climbs[best].path.length) best = i;
		});
		return best;
	});
	const moving = $derived.by(() => {
		if (!active || !climbing) return 0;
		const i = stepper.index;
		return active.frames[i].filter(
			(p, s) => sqDistance(p, active!.frames[Math.max(0, i - 1)][s]) > 0
		).length;
	});
	function runAlgo() {
		const frames = climbFrames(algo.climbs);
		run = { X, bw, frames };
		stepper.load(frames.length);
	}
	$effect(() => {
		if (run && !active) stepper.pause();
	});

	const r2 = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 2) : '–');
	const suggested = $derived(estimateBandwidth(X, 0.3));
	const metric = $derived(V[algoScore.kind]);

	/** Index of the highlighted window in Algorithm mode. */
	const inside = (c: number[], i: number) => sqDistance(X[i], c) <= bw * bw;
	const shownLabels = $derived(mode === 'manual' ? yourLabels : climbing ? null : algo.labels);
	const pointClass = (i: number) => {
		if (mode === 'manual') {
			if (yourLabels || !windows.length) return '';
			return windows.some((_, w) => inside(currentPos(w), i)) ? '' : 'faded';
		}
		if (!climbing || !frame) return '';
		return inside(frame[featured], i) ? '' : 'faded';
	};
	const currentPos = (w: number) => climbs[w].path[pos[w]];
</script>

<ViewLayout bind:mode {lang}>
	{#snippet controls()}
		<div class="buttons">
			{#if mode === 'manual'}
				<Button onclick={clear} disabled={!windows.length}>{L.clear}</Button>
			{:else}
				<Button variant="primary" onclick={runAlgo}>{L.run}</Button>
			{/if}
		</div>
	{/snippet}
	{#snippet status()}
		{#if mode === 'model'}
			{#if active}<PlayControls {stepper} />{/if}
			<p class="phase" role="status">
				{#if !active}{L.phaseIdle}{:else if climbing}{fill(L.phaseClimb, {
						n: moving
					})}{:else}{L.phaseDone}{/if}
			</p>
		{/if}
	{/snippet}
	{#snippet plot()}
		<ClusterPlot
			{X}
			labels={shownLabels}
			label={L.chart}
			{pointClass}
			onpick={mode === 'manual' ? (x, y) => drop(x, y) : undefined}
		>
			{#snippet over({ x, y })}
				{#if mode === 'manual'}
					{#each climbs as cl, i (i)}
						<polyline
							class="trail"
							points={cl.path
								.slice(0, pos[i] + 1)
								.map((p) => `${x(p[0])},${y(p[1])}`)
								.join(' ')}
						/>
						<circle
							class="window"
							cx={x(currentPos(i)[0])}
							cy={y(currentPos(i)[1])}
							r={dataRadius(bw, x)}
						/>
						<circle class="dot" cx={x(currentPos(i)[0])} cy={y(currentPos(i)[1])} r="3.5" />
					{/each}
					{#each peaks as c, i (i)}
						<circle class="peak" cx={x(c[0])} cy={y(c[1])} r="8" style="--c: {clusterColor(i)}" />
					{/each}
				{:else if climbing && frame}
					<polyline
						class="trail"
						points={algo.climbs[featured].path
							.slice(0, stepper.index + 1)
							.map((p) => `${x(p[0])},${y(p[1])}`)
							.join(' ')}
					/>
					<circle
						class="window"
						cx={x(frame[featured][0])}
						cy={y(frame[featured][1])}
						r={dataRadius(bw, x)}
					/>
					{#each frame as p, i (i)}
						<circle class="dot small" cx={x(p[0])} cy={y(p[1])} r="2" />
					{/each}
				{:else}
					{#each algo.centers as c, i (i)}
						<circle
							class="window"
							style="--c: {clusterColor(i)}"
							cx={x(c[0])}
							cy={y(c[1])}
							r={dataRadius(bw, x)}
						/>
						<circle class="peak" cx={x(c[0])} cy={y(c[1])} r="8" style="--c: {clusterColor(i)}" />
					{/each}
				{/if}
			{/snippet}
		</ClusterPlot>
		{#if mode === 'manual'}
			<p class="hint">{windows.length ? fill(L.hint, { max: MAX_WINDOWS }) : L.empty}</p>
		{/if}
	{/snippet}
	{#snippet readout()}
		<Scoreboard
			{metric}
			higherIsBetter
			yours={yourScore?.value ?? 0}
			best={algoScore.value}
			bestLabel={L.algorithm}
			matchedText={mode === 'model' ? '' : undefined}
			format={r2}
		/>
		<ScoreNote kind={algoScore.kind} {lang} />
		{#if mode === 'manual' && windows.length}
			<p class="note strong">
				{allDone ? fill(L.yourPeaks, { n: peaks.length }) : L.waiting}
			</p>
		{/if}
		<p class="note strong">{fill(L.peaks, { n: algo.centers.length })}</p>
		<p class="note">{fill(L.suggestion, { v: fmt(lang, suggested, 2) })}</p>
	{/snippet}
</ViewLayout>

<style>
	.trail {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
		pointer-events: none;
	}
	.window {
		fill: color-mix(in srgb, var(--c, var(--series-3)) 14%, transparent);
		stroke: var(--c, var(--series-3));
		stroke-width: 1.5;
		pointer-events: none;
	}
	.dot {
		fill: var(--ink);
		stroke: var(--surface);
		stroke-width: 1;
		pointer-events: none;
	}
	.dot.small {
		fill: var(--ink-2);
		stroke-width: 0.5;
	}
	.peak {
		fill: var(--c, var(--series-3));
		stroke: var(--ink);
		stroke-width: 2;
		pointer-events: none;
	}
</style>
