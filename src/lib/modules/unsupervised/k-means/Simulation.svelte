<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		assignLabels,
		elbowCurve,
		fitKMeans,
		inertia,
		kmeansPath,
		silhouette,
		type KMeansState,
		type KMeansStep
	} from '#lib/ml/kmeans.ts';
	import { deliveryStops, STOP_BOUNDS } from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const K_MAX = 5;
	const ELBOW_MAX = 8;
	/** Starting depots for k = 2…5: the first ones sit in the south-west and leave the north empty. */
	const START: Point[] = [
		{ x: 1.5, y: 1.5 },
		{ x: 3, y: 3.5 },
		{ x: 8.5, y: 2 },
		{ x: 9, y: 5 },
		{ x: 0.8, y: 5.5 }
	];
	const [XB, YB] = STOP_BOUNDS;
	const clusterColor = (i: number) => `var(--series-${(i % 5) + 1})`;

	const text = {
		en: {
			k: 'Number of depots (k)',
			hint: 'Drag the depots. Every stop joins its nearest depot.',
			xAxis: 'km east',
			yAxis: 'km north',
			chart:
				'Map of delivery stops coloured by their nearest depot, with the depots as large circles and a line from each stop to its depot.',
			depot: 'Depot {n} at {x} km east, {y} km north',
			legStops: 'stops (by nearest depot)',
			legDepot: 'depot',
			legTrail: 'where the depots came from',
			phaseInit: 'Start: your depots, no stop assigned yet.',
			phaseAssign: 'Assign each stop to the nearest depot.',
			phaseUpdate: 'Move each depot to the mean of its stops.',
			phaseDone: 'Nothing changes any more: converged.',
			restarts: 'Best of 10 random k-means++ starts',
			restartsNote:
				'Ten starts from spread-out random stops, each run to the end; the lowest inertia wins.',
			restart: 'Start again from your depots',
			metric: 'Inertia',
			unit: 'km²',
			bestOf: 'Best of 10 starts',
			bestFit: 'Best fit',
			silhouette: 'Silhouette of this grouping: {s} (1 = clearly separated, 0 = overlapping).',
			silNone: 'Silhouette needs at least two non-empty groups.',
			elbow: 'Inertia of the best fit for k = 1…8',
			elbowChart: 'Line chart of the best inertia for k from 1 to 8; the current k is marked.',
			elbowK: 'k',
			emptyDepots: 'A depot without stops stays where it is.'
		},
		de: {
			k: 'Anzahl Depots (k)',
			hint: 'Zieh die Depots. Jeder Stopp gehört zum nächsten Depot.',
			xAxis: 'km nach Osten',
			yAxis: 'km nach Norden',
			chart:
				'Karte der Lieferstopps, eingefärbt nach dem nächsten Depot, mit den Depots als großen Kreisen und einer Linie von jedem Stopp zu seinem Depot.',
			depot: 'Depot {n} bei {x} km Ost, {y} km Nord',
			legStops: 'Stopps (nach nächstem Depot)',
			legDepot: 'Depot',
			legTrail: 'woher die Depots kamen',
			phaseInit: 'Start: deine Depots, noch kein Stopp zugeordnet.',
			phaseAssign: 'Jeden Stopp dem nächsten Depot zuordnen.',
			phaseUpdate: 'Jedes Depot auf den Mittelwert seiner Stopps verschieben.',
			phaseDone: 'Nichts ändert sich mehr: konvergiert.',
			restarts: 'Beste von 10 zufälligen k-means++-Starts',
			restartsNote:
				'Zehn Starts von verstreuten zufälligen Stopps aus, jeder bis zum Ende gerechnet; die kleinste Inertia gewinnt.',
			restart: 'Neu von deinen Depots starten',
			metric: 'Inertia',
			unit: 'km²',
			bestOf: 'Beste von 10 Starts',
			bestFit: 'Beste Lösung',
			silhouette: 'Silhouette dieser Gruppierung: {s} (1 = klar getrennt, 0 = überlappend).',
			silNone: 'Die Silhouette braucht mindestens zwei nicht leere Gruppen.',
			elbow: 'Inertia der besten Lösung für k = 1…8',
			elbowChart:
				'Liniendiagramm der besten Inertia für k von 1 bis 8; das aktuelle k ist markiert.',
			elbowK: 'k',
			emptyDepots: 'Ein Depot ohne Stopps bleibt, wo es ist.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	const stops = deliveryStops;
	const X = stops.map((p) => [p.x, p.y]);
	const elbow = elbowCurve(X, ELBOW_MAX, { seed: 0, nInit: 20 });
	const bestByK: Record<number, KMeansState & { inertia: number }> = {};
	function bestFor(k: number) {
		return (bestByK[k] ??= fitKMeans(X, k, { seed: 0, nInit: 20 }));
	}

	type Run =
		| { kind: 'lloyd'; k: number; start: string; path: KMeansStep[] }
		| { kind: 'restarts'; k: number; fit: KMeansState & { inertia: number } };

	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(3);
	let depotsAll = $state<Point[]>(START.map((p) => ({ ...p })));
	let run = $state<Run | null>(null);
	const stepper = new Stepper({ interval: 600 });

	const depots = $derived(depotsAll.slice(0, k));
	const startKey = $derived(JSON.stringify(depots));
	const yourCentroids = $derived(depots.map((p) => [p.x, p.y]));
	const active = $derived(
		mode === 'model' && run && run.k === k && (run.kind === 'restarts' || run.start === startKey)
			? run
			: null
	);
	const step = $derived(active?.kind === 'lloyd' ? active.path[stepper.index] : null);

	/** What the map shows: centroids and (possibly not yet assigned) labels. */
	const shown = $derived.by(() => {
		if (active?.kind === 'restarts') return active.fit;
		if (step) return step;
		return { centroids: yourCentroids, labels: assignLabels(X, yourCentroids) };
	});
	const unassigned = $derived(shown.labels.some((l) => l < 0));
	const drawLabels = $derived(shown.labels);
	const shownInertia = $derived(inertia(X, shown.centroids));
	const best = $derived(bestFor(k));
	const sil = $derived(unassigned ? NaN : silhouette(X, shown.labels));

	/** Centroid positions of all earlier states, per cluster, for the trail. */
	const trail = $derived.by(() => {
		if (!step || active?.kind !== 'lloyd') return [];
		const states = active.path.slice(0, stepper.index + 1);
		return depots.map((_, c) => {
			const pts: Point[] = [];
			for (const s of states) {
				const [x, y] = s.centroids[c];
				const last = pts.at(-1);
				if (!last || last.x !== x || last.y !== y) pts.push({ x, y });
			}
			return pts;
		});
	});
	const finished = $derived(
		step !== null && active?.kind === 'lloyd' && stepper.index === active.path.length - 1
	);
	const phaseText = $derived(
		!step
			? ''
			: finished
				? L.phaseDone
				: step.phase === 'init'
					? L.phaseInit
					: step.phase === 'assign'
						? L.phaseAssign
						: L.phaseUpdate
	);

	$effect(() => () => stepper.pause());

	function runLloyd() {
		const path = kmeansPath(X, yourCentroids);
		run = { kind: 'lloyd', k, start: startKey, path };
		stepper.load(path.length);
	}
	function runRestarts() {
		stepper.pause();
		run = { kind: 'restarts', k, fit: fitKMeans(X, k, { seed: 3, nInit: 10 }) };
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		run = null;
		k = 3;
		depotsAll = START.map((p) => ({ ...p }));
	}

	function setHandles(next: Point[]) {
		depotsAll = [...next, ...depotsAll.slice(next.length)].map((p) => ({
			x: Number(p.x.toFixed(2)),
			y: Number(p.y.toFixed(2))
		}));
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 300), 460)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: L.legStops, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legDepot, color: 'var(--ink)', kind: 'swatch' as const },
		...(trail.length ? [{ label: L.legTrail, color: 'var(--ink-2)', dashed: true }] : [])
	]);
	const fmtI = (v: number) => fmt(lang, v, 1);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const algoText = $derived(active !== null);
	const yoursScore = $derived(inertia(X, yourCentroids));
	const maxElbow = Math.max(...elbow);
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<Slider label={L.k} bind:value={k} min={2} max={K_MAX} step={1} format={(v) => String(v)} />
	</div>

	{#if mode === 'model'}
		<div class="controls">
			<div class="buttons">
				<Button variant="primary" onclick={runLloyd}
					>{active?.kind === 'lloyd' ? L.restart : t(lang, 'fit.run')}</Button
				>
				<Button onclick={runRestarts}>{L.restarts}</Button>
			</div>
		</div>
		<PlayControls {stepper} />
		<p class="phase" role="status">
			{#if active?.kind === 'restarts'}{L.restartsNote}{:else}{phaseText}{/if}
		</p>
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(XB).range([0, innerWidth])}
					{@const y = scaleLinear().domain(YB).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={5} format={fmtNum} />
					{#each stops as p, i (i)}
						{@const c = drawLabels[i]}
						{#if c >= 0}
							<line
								class="link"
								x1={x(p.x)}
								y1={y(p.y)}
								x2={x(shown.centroids[c][0])}
								y2={y(shown.centroids[c][1])}
								style="--c: {clusterColor(c)}"
							/>
						{/if}
					{/each}
					{#each trail as pts, c (c)}
						{#if pts.length > 1}
							<polyline
								class="trail"
								points={pts.map((p) => `${x(p.x)},${y(p.y)}`).join(' ')}
								style="--c: {clusterColor(c)}"
							/>
							<circle
								class="origin"
								cx={x(pts[0].x)}
								cy={y(pts[0].y)}
								r="4.5"
								style="--c: {clusterColor(c)}"
							/>
						{/if}
					{/each}
					{#each stops as p, i (i)}
						{@const c = drawLabels[i]}
						<circle
							class="pt"
							cx={x(p.x)}
							cy={y(p.y)}
							r="5"
							style="--c: {c >= 0 ? clusterColor(c) : 'var(--ink-2)'}"
						/>
					{/each}
					{#if mode === 'manual'}
						<DraggablePoints
							bind:points={() => depots, setHandles}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							stepX={0.1}
							stepY={0.1}
							radius={9}
							color="var(--ink)"
							describe={(p) =>
								fill(L.depot, {
									n: depots.indexOf(p) + 1,
									x: fmt(lang, p.x, 1),
									y: fmt(lang, p.y, 1)
								})}
						/>
					{:else}
						{#each shown.centroids as c, i (i)}
							<circle
								class="depot"
								cx={x(c[0])}
								cy={y(c[1])}
								r="9"
								style="--c: {clusterColor(i)}"
							/>
						{/each}
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<Scoreboard
				metric="{L.metric} ({L.unit})"
				yoursLabel={algoText ? t(lang, 'fit.current') : undefined}
				yoursColor={algoText ? 'var(--series-2)' : undefined}
				yours={algoText ? shownInertia : yoursScore}
				best={best.inertia}
				bestLabel={L.bestFit}
				matchedText={algoText ? '' : undefined}
				format={fmtI}
			/>
			<p class="note">
				{Number.isFinite(sil) ? fill(L.silhouette, { s: fmt(lang, sil, 2) }) : L.silNone}
			</p>
			<Chart
				label={L.elbowChart}
				height={170}
				margin={{ top: 10, right: 12, bottom: 32, left: 46 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const sx = scaleLinear().domain([1, ELBOW_MAX]).range([0, innerWidth])}
					{@const sy = scaleLinear().domain([0, maxElbow]).nice().range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => fmt(lang, v, 0)} grid />
					<AxisX
						scale={sx}
						{innerHeight}
						ticks={ELBOW_MAX}
						label={L.elbowK}
						format={(v) => String(v)}
					/>
					<Line
						points={elbow.map((v, i) => ({ x: i + 1, y: v }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-1)"
					/>
					{#each elbow as v, i (i)}
						<circle
							class="ept"
							class:cur={i + 1 === k}
							cx={sx(i + 1)}
							cy={sy(v)}
							r={i + 1 === k ? 6 : 3.5}
						/>
					{/each}
				{/snippet}
			</Chart>
			<p class="note">{L.elbow}</p>
		</div>
	</div>
</div>

<PythonPanel code={python({ stops, k, depots: depots.map((p) => [p.x, p.y]) })} />

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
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
	.phase {
		margin: 0;
		font-weight: 600;
		min-height: 1.5em;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 1.2;
	}
	.link {
		stroke: var(--c);
		stroke-opacity: 0.3;
		stroke-width: 1;
	}
	.trail {
		fill: none;
		stroke: var(--c);
		stroke-width: 2;
		stroke-dasharray: 4 3;
	}
	.origin {
		fill: var(--surface);
		stroke: var(--c);
		stroke-width: 2;
	}
	.depot {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 2;
	}
	.ept {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.ept.cur {
		fill: var(--series-2);
		stroke: var(--ink);
		stroke-width: 2;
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
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
