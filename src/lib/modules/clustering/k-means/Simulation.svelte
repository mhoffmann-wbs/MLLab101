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
		adjustedRandIndex,
		type KMeansState
	} from '#lib/ml/kmeans.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import { covEllipse, fitGmmRestarts, predictComponent } from '#lib/ml/gmm.ts';
	import {
		deliveryStops,
		placeOf,
		streetOf,
		streetStops,
		STOP_BOUNDS,
		townVillageStops
	} from '#lib/data/clusters.ts';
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
	/** Streets example: the depots start in a row along the northern and southern edge. */
	const START_STREETS: Point[] = [
		{ x: 3, y: 8.5 },
		{ x: 7, y: 8.5 },
		{ x: 5, y: 1 },
		{ x: 1.5, y: 1 },
		{ x: 8.5, y: 1 }
	];
	/** Town-and-village example: both depots start north of the town. */
	const START_PLACES: Point[] = [
		{ x: 2, y: 8.5 },
		{ x: 5, y: 8.5 },
		{ x: 5, y: 1 },
		{ x: 1.5, y: 1 },
		{ x: 8.5, y: 1 }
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
			phaseInit:
				'Start: your depots, no stop assigned yet. Drag them if you like, then take the first step.',
			phaseRandom:
				'Start: depots on {k} randomly chosen stops, no stop assigned yet. Drag them if you like, then take the first step.',
			phaseMoved: 'Restarted from where you dragged the depots. Take the next step.',
			phaseAssign: 'Every stop joined its nearest depot.',
			phaseUpdate: 'Every depot moved to the mean of its stops.',
			phaseDone: 'Nothing changes any more: converged after {n} moves.',
			fromYours: 'Start from your depots',
			random: 'Random start',
			nextAssign: 'Next: assign stops',
			nextUpdate: 'Next: move depots',
			converged: 'Converged',
			dragHint: 'Drag a depot at any time to restart from there.',
			restarts: 'Best of 10 random k-means++ starts',
			restartsNote:
				'Ten starts from spread-out random stops, each run to the end; the lowest inertia wins.',
			metric: 'Inertia',
			unit: 'km²',
			bestOf: 'Best of 10 starts',
			bestFit: 'Best fit',
			silhouette: 'Silhouette of this grouping: {s} (1 = clearly separated, 0 = overlapping).',
			silNone: 'Silhouette needs at least two non-empty groups.',
			elbow: 'Inertia of the best fit for k = 1…8',
			elbowChart: 'Line chart of the best inertia for k from 1 to 8; the current k is marked.',
			elbowK: 'k',
			emptyDepots: 'A depot without stops stays where it is.',
			exTown: 'Neighbourhoods',
			exStreets: 'Two long streets',
			scenarioTown: 'Stops in three neighbourhoods of different size: where do the depots go?',
			scenarioStreets:
				'50 stops along two long parallel streets. One delivery route per street would be natural: does K-Means find the streets?',
			gmm: 'Gaussian mixture (best of 10 random starts)',
			gmmNote:
				'Two Gaussians with their own shape, fitted by EM from 10 random starts; the highest likelihood wins. Ellipses: 2 standard deviations.',
			legEllipse: 'Gaussian (2 standard deviations)',
			ari: 'Agreement with the two streets (adjusted Rand index): {a}. 1 = exactly the streets, 0 = no better than chance.',
			exPlaces: 'Town and village',
			scenarioPlaces:
				'60 stops spread over a town and 12 in a small village to the east. Two depots, one per place: where does K-Means draw the line between them?',
			ariPlaces:
				'Agreement with town and village (adjusted Rand index): {a}. 1 = exactly the two places, 0 = no better than chance.',
			stolen: 'Town stops that go to the village depot: {n} of 60.'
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
			phaseInit:
				'Start: deine Depots, noch kein Stopp zugeordnet. Zieh sie, wenn du willst, und mach dann den ersten Schritt.',
			phaseRandom:
				'Start: Depots auf {k} zufällig gewählten Stopps, noch kein Stopp zugeordnet. Zieh sie, wenn du willst, und mach dann den ersten Schritt.',
			phaseMoved: 'Neu gestartet, wo du die Depots hingezogen hast. Mach den nächsten Schritt.',
			phaseAssign: 'Jeder Stopp hat sich dem nächsten Depot angeschlossen.',
			phaseUpdate: 'Jedes Depot ist auf den Mittelwert seiner Stopps gewandert.',
			phaseDone: 'Nichts ändert sich mehr: konvergiert nach {n} Verschiebungen.',
			fromYours: 'Von deinen Depots starten',
			random: 'Zufälliger Start',
			nextAssign: 'Weiter: Stopps zuordnen',
			nextUpdate: 'Weiter: Depots verschieben',
			converged: 'Konvergiert',
			dragHint: 'Zieh jederzeit ein Depot, um von dort neu zu starten.',
			restarts: 'Beste von 10 zufälligen k-means++-Starts',
			restartsNote:
				'Zehn Starts von verstreuten zufälligen Stopps aus, jeder bis zum Ende gerechnet; die kleinste Inertia gewinnt.',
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
			emptyDepots: 'Ein Depot ohne Stopps bleibt, wo es ist.',
			exTown: 'Stadtviertel',
			exStreets: 'Zwei lange Straßen',
			scenarioTown: 'Stopps in drei unterschiedlich großen Vierteln: Wohin kommen die Depots?',
			scenarioStreets:
				'50 Stopps entlang zweier langer, paralleler Straßen. Eine Lieferroute pro Straße wäre naheliegend: Findet K-Means die Straßen?',
			gmm: 'Gaußsche Mischung (beste von 10 zufälligen Starts)',
			gmmNote:
				'Zwei Gaußverteilungen mit eigener Form, per EM von 10 zufälligen Starts aus angepasst; die höchste Likelihood gewinnt. Ellipsen: 2 Standardabweichungen.',
			legEllipse: 'Gaußverteilung (2 Standardabweichungen)',
			ari: 'Übereinstimmung mit den zwei Straßen (Adjusted Rand Index): {a}. 1 = genau die Straßen, 0 = nicht besser als Zufall.',
			exPlaces: 'Stadt und Dorf',
			scenarioPlaces:
				'60 Stopps verteilt über eine Stadt und 12 in einem kleinen Dorf im Osten. Zwei Depots, eines pro Ort: Wo zieht K-Means die Grenze zwischen ihnen?',
			ariPlaces:
				'Übereinstimmung mit Stadt und Dorf (Adjusted Rand Index): {a}. 1 = genau die zwei Orte, 0 = nicht besser als Zufall.',
			stolen: 'Stopps der Stadt, die zum Depot des Dorfs gehen: {n} von 60.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	type Example = 'town' | 'streets' | 'places';
	const EXAMPLES: Record<
		Example,
		{ stops: typeof deliveryStops; start: Point[]; k: number; truth?: number[] }
	> = {
		town: { stops: deliveryStops, start: START, k: 3 },
		streets: { stops: streetStops, start: START_STREETS, k: 2, truth: streetOf },
		places: { stops: townVillageStops, start: START_PLACES, k: 2, truth: placeOf }
	};
	let example = $state<Example>('town');
	const ex = $derived(EXAMPLES[example]);
	const stops = $derived(ex.stops);
	const X = $derived(stops.map((p) => [p.x, p.y]));
	// 50 restarts: on the streets 20 can still miss the lowest inertia (133.10 vs 133.21)
	const FIT = { seed: 0, nInit: 50 };
	const elbows: Partial<Record<Example, number[]>> = {};
	const elbow = $derived((elbows[example] ??= elbowCurve(X, ELBOW_MAX, FIT)));
	const bestByK: Record<string, KMeansState & { inertia: number }> = {};
	function bestFor(k: number) {
		return (bestByK[`${example}${k}`] ??= fitKMeans(X, k, FIT));
	}

	/** The restarts or the mixture, shown instead of the Lloyd run while set. */
	type Run =
		| { kind: 'restarts'; k: number; fit: KMeansState & { inertia: number } }
		| { kind: 'gmm'; k: number; fit: KMeansState; ellipses: Ellipse[] };
	interface Ellipse {
		cx: number;
		cy: number;
		rx: number;
		ry: number;
		angle: number;
	}

	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(3);
	let depotsAll = $state<Point[]>(START.map((p) => ({ ...p })));

	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}
	const exampleOptions = $derived([
		{ value: 'town' as const, label: L.exTown },
		{ value: 'streets' as const, label: L.exStreets },
		{ value: 'places' as const, label: L.exPlaces }
	]);
	let run = $state.raw<Run | null>(null);
	const stepper = new Stepper({ interval: 700 });

	const depots = $derived(depotsAll.slice(0, k));
	const yourCentroids = $derived(depots.map((p) => [p.x, p.y]));
	const active = $derived(mode === 'model' && run && run.k === k ? run : null);

	/** Start depots of the Lloyd run (Algorithm mode) and where they came from. */
	let start = $state<Point[]>([]);
	let source = $state<'yours' | 'random' | 'moved'>('yours');
	let randomSeed = 1;
	const path = $derived(
		start.length
			? kmeansPath(
					X,
					start.map((p) => [p.x, p.y])
				)
			: []
	);
	// A new start begins at its first state, paused: you take the steps
	$effect(() => {
		stepper.load(path.length, { play: false });
	});
	// Entering Algorithm mode or changing k: start from your depots
	$effect(() => {
		if (mode === 'model' && start.length !== k) useYours();
	});
	const lloyd = $derived(mode === 'model' && !active && path.length > 0);
	const index = $derived(Math.min(stepper.index, Math.max(0, path.length - 1)));
	const step = $derived(lloyd ? path[index] : null);

	/** What the map shows: centroids and (possibly not yet assigned) labels. */
	const shown = $derived.by(() => {
		if (active) return active.fit;
		if (step) return step;
		return { centroids: yourCentroids, labels: assignLabels(X, yourCentroids) };
	});
	const unassigned = $derived(shown.labels.some((l) => l < 0));
	const drawLabels = $derived(shown.labels);
	const shownInertia = $derived(
		unassigned ? inertia(X, shown.centroids) : inertia(X, shown.centroids, shown.labels)
	);
	const truth = $derived(ex.truth);
	const ari = $derived(truth && !unassigned ? adjustedRandIndex(truth, shown.labels) : NaN);
	const ariText = $derived(example === 'places' ? L.ariPlaces : L.ari);
	/** Town-and-village example: town stops that share a depot with most of the village. */
	function stolenCount(labels: number[]): number {
		const counts = Array.from({ length: K_MAX }, () => 0);
		for (const l of labels.slice(60)) counts[l]++;
		const main = counts.indexOf(Math.max(...counts));
		return labels.slice(0, 60).filter((l) => l === main).length;
	}
	const best = $derived(bestFor(k));
	const sil = $derived(unassigned ? NaN : silhouette(X, shown.labels));

	/** Centroid positions of all earlier states, per cluster, for the trail. */
	const trail = $derived.by(() => {
		if (!step) return [];
		const states = path.slice(0, index + 1);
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
	const finished = $derived(step !== null && index >= path.length - 1);
	const moves = $derived(path.slice(0, index + 1).filter((s) => s.phase === 'update').length);
	const phaseText = $derived.by(() => {
		if (!step) return '';
		if (finished) return fill(L.phaseDone, { n: moves });
		if (step.phase === 'init')
			return source === 'random'
				? fill(L.phaseRandom, { k })
				: source === 'moved'
					? L.phaseMoved
					: L.phaseInit;
		return step.phase === 'assign' ? L.phaseAssign : L.phaseUpdate;
	});
	const nextLabel = $derived(
		finished ? L.converged : step?.phase === 'assign' ? L.nextUpdate : L.nextAssign
	);
	/** The current step's depots as draggable handles; a drag restarts from there. */
	const handles = $derived(step ? step.centroids.map(([x, y]) => ({ x, y })) : []);
	function setStartHandles(next: Point[]) {
		if (index > 0) source = 'moved';
		start = next.map((p) => ({ x: Number(p.x.toFixed(2)), y: Number(p.y.toFixed(2)) }));
	}

	$effect(() => () => stepper.pause());

	function useYours() {
		start = depots.map((p) => ({ ...p }));
		source = 'yours';
		run = null;
	}
	function useRandom() {
		const rng = createRng(randomSeed++);
		const picks: number[] = [];
		while (picks.length < k) {
			const i = Math.floor(rng.next() * stops.length);
			if (!picks.includes(i)) picks.push(i);
		}
		start = picks.map((i) => ({ x: stops[i].x, y: stops[i].y }));
		source = 'random';
		run = null;
	}
	function runRestarts() {
		stepper.pause();
		run = { kind: 'restarts', k, fit: fitKMeans(X, k, { seed: 3, nInit: 10 }) };
	}
	function runGmm() {
		stepper.pause();
		const { mixture } = fitGmmRestarts(X, k, { seed: 0, nInit: 10 });
		run = {
			kind: 'gmm',
			k,
			fit: { centroids: mixture.map((g) => g.mean), labels: predictComponent(X, mixture) },
			ellipses: mixture.map((g) => ({
				cx: g.mean[0],
				cy: g.mean[1],
				...covEllipse(g.cov)
			}))
		};
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		run = null;
		start = [];
		k = ex.k;
		depotsAll = ex.start.map((p) => ({ ...p }));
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
		...(trail.length ? [{ label: L.legTrail, color: 'var(--ink-2)', dashed: true }] : []),
		...(active?.kind === 'gmm'
			? [{ label: L.legEllipse, color: 'var(--ink-2)', kind: 'ring' as const }]
			: [])
	]);
	const fmtI = (v: number) => fmt(lang, v, 1);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const algoText = $derived(mode === 'model');
	/** Closed 2-σ outline of a Gaussian, sampled in data space and mapped through the scales. */
	function outline(e: Ellipse, x: (v: number) => number, y: (v: number) => number): string {
		const c = Math.cos(e.angle);
		const s = Math.sin(e.angle);
		let d = '';
		for (let i = 0; i < 72; i++) {
			const t0 = (i / 72) * 2 * Math.PI;
			const u = 2 * e.rx * Math.cos(t0);
			const v = 2 * e.ry * Math.sin(t0);
			d += `${i ? 'L' : 'M'}${x(e.cx + u * c - v * s).toFixed(1)},${y(e.cy + u * s + v * c).toFixed(1)}`;
		}
		return d + 'Z';
	}
	const yoursScore = $derived(inertia(X, yourCentroids));
	const yourLabels = $derived(assignLabels(X, yourCentroids));
	const yoursAri = $derived(truth ? adjustedRandIndex(truth, yourLabels) : NaN);
	const maxElbow = $derived(Math.max(...elbow));
</script>

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={() => example, setExample}
			/>
		</div>
		<p class="note scenario">
			{example === 'streets'
				? L.scenarioStreets
				: example === 'places'
					? L.scenarioPlaces
					: L.scenarioTown}
		</p>
	</div>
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
				<Button onclick={useYours}>{L.fromYours}</Button>
				<Button onclick={useRandom}>{L.random}</Button>
				<Button onclick={runRestarts}>{L.restarts}</Button>
				{#if truth}<Button onclick={runGmm}>{L.gmm}</Button>{/if}
			</div>
		</div>
		{#if lloyd}
			<div class="buttons">
				<Button variant="primary" onclick={() => stepper.step(1)} disabled={finished}
					>{nextLabel}</Button
				>
			</div>
			<PlayControls {stepper} />
		{/if}
		<p class="phase" role="status">
			{#if active?.kind === 'restarts'}{L.restartsNote}{:else if active?.kind === 'gmm'}{L.gmmNote}{:else}{phaseText}{/if}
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
					{#if active?.kind === 'gmm'}
						{#each active.ellipses as e, i (i)}
							<path class="ell" d={outline(e, x, y)} style="--c: {clusterColor(i)}" />
						{/each}
					{/if}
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
					{:else if lloyd}
						{#each shown.centroids as c, i (i)}
							<circle
								class="halo"
								cx={x(c[0])}
								cy={y(c[1])}
								r="13"
								style="--c: {clusterColor(i)}"
							/>
						{/each}
						<DraggablePoints
							bind:points={() => handles, setStartHandles}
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
									n: handles.indexOf(p) + 1,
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
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{:else if lloyd}<p class="hint">
					{L.dragHint}
				</p>{/if}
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
			{#if truth}
				{@const a = algoText ? ari : yoursAri}
				{#if Number.isFinite(a)}
					<p class="note strong">{fill(ariText, { a: fmt(lang, a, 2) })}</p>
				{/if}
				{#if example === 'places' && (!algoText || !unassigned)}
					<p class="note">
						{fill(L.stolen, { n: stolenCount(algoText ? shown.labels : yourLabels) })}
					</p>
				{/if}
			{/if}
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

<PythonPanel
	code={python({
		stops,
		k,
		depots: (lloyd ? start : depots).map((p) => [p.x, p.y]),
		truth: example === 'town' ? undefined : example
	})}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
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
	.ell {
		fill: color-mix(in srgb, var(--c) 10%, transparent);
		stroke: var(--c);
		stroke-width: 2;
	}
	.halo {
		fill: none;
		stroke: var(--c);
		stroke-width: 4;
		pointer-events: none;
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
	.note.strong {
		color: var(--ink);
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
