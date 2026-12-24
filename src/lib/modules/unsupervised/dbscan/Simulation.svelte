<script lang="ts">
	import { scaleLinear } from 'd3';
	import { untrack } from 'svelte';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { dbscan, dbscanEvents, epsNeighborhoods, kDistances } from '#lib/ml/dbscan.ts';
	import { adjustedRandIndex, fitKMeans } from '#lib/ml/kmeans.ts';
	import {
		DENSITY_BOUNDS,
		densityFixes,
		densityGroups,
		PATH_BOUNDS,
		pathFixGroups,
		pathFixes
	} from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	type Example = 'paths' | 'densities';
	const EXAMPLES = {
		paths: { fixes: pathFixes, groups: pathFixGroups, bounds: PATH_BOUNDS, eps: 0.12, min: 4 },
		densities: {
			fixes: densityFixes,
			groups: densityGroups,
			bounds: DENSITY_BOUNDS,
			eps: 0.08,
			min: 5
		}
	};
	/** ε values of the agreement curve in the densities example. */
	const EPS_GRID = Array.from({ length: 48 }, (_, i) => Number((0.03 + 0.01 * i).toFixed(2)));

	const text = {
		en: {
			eps: 'Radius ε (km)',
			minSamples: 'Min. samples (incl. the point itself)',
			xAxis: 'km east',
			yAxis: 'km north',
			chart:
				'Map of GPS fixes in a park, coloured by the clusters DBSCAN finds for your radius and minimum number of samples. Noise is drawn as grey crosses.',
			chartSteps:
				'Map of GPS fixes in a park. DBSCAN labels the points one after another; points not yet reached are hollow and grey.',
			fix: 'Fix {i}, {x} km east, {y} km north: {kind}',
			kindCore: 'core point',
			kindBorder: 'border point',
			kindNoise: 'noise',
			hintPick: 'Click a fix, or move between fixes with the arrow keys, to draw its ε circle.',
			hintNone: 'No fix selected.',
			picked: 'Fix {i}: {n} points within ε (itself included) → {kind}.',
			pickedCore: 'That is at least {m}, so it is a core point.',
			pickedBorder:
				'That is fewer than {m}, but a core point is within ε, so it is a border point.',
			pickedNoise: 'That is fewer than {m} and no core point is within ε, so it is noise.',
			legCore: 'core point',
			legBorder: 'border point',
			legNoise: 'noise',
			legOpen: 'not reached yet',
			legNote: 'Colour and shape = cluster',
			clusters: 'Clusters',
			noise: 'Noise points',
			cores: 'Core points',
			metric: 'Adjusted Rand index (1 = the true paths)',
			metricGroups: 'Adjusted Rand index (1 = the true groups)',
			kmeans: 'K-Means (k = 2)',
			capStart: 'Press play: DBSCAN starts at the first core point it finds.',
			capSeed: 'Cluster {c} starts at a core point.',
			capCore: 'A core point joins cluster {c}; its neighbours will follow.',
			capBorder: 'A border point joins cluster {c}: few neighbours, but next to a core point.',
			capNoise: 'Left over: no core point reaches this point. Noise.',
			capDone: 'Done: {c} clusters, {n} noise points.',
			stepCount: '{i} of {n} points labelled',
			kdist: 'k-distance plot',
			kdistChart:
				'Line chart of every fix’s distance to its min-samples-th nearest fix, sorted ascending, with a horizontal rule at your ε.',
			kdistX: 'fixes, sorted',
			kdistY: 'distance (km)',
			kdistNote:
				'Fixes below the ε rule are core points ({n} of {total}). The knee, where the curve turns steeply upward, suggests an ε.',
			exPaths: 'Two paths',
			exDensities: 'Different densities',
			scenarioPaths: 'GPS fixes along two curved paths in a park, plus stray fixes.',
			scenarioDensities:
				'A crowded playground right next to a café terrace, a wide meadow with fewer people, and stray fixes. Can one ε find all three?',
			bestEps: 'Best single ε (min. samples {m})',
			sweep: 'Agreement for every ε (min. samples {m})',
			sweepChart:
				'Line chart of the adjusted Rand index of DBSCAN against ε at your minimum number of samples, with your ε marked.',
			sweepY: 'adj. Rand index',
			sweepNote:
				'The best any single ε reaches here is {best}, at ε = {eps}. Small ε keeps playground and café apart but calls the meadow noise; large ε holds the meadow together but merges the two.'
		},
		de: {
			eps: 'Radius ε (km)',
			minSamples: 'Mindestanzahl (Punkt selbst zählt mit)',
			xAxis: 'km nach Osten',
			yAxis: 'km nach Norden',
			chart:
				'Karte von GPS-Punkten in einem Park, eingefärbt nach den Clustern, die DBSCAN für deinen Radius und deine Mindestanzahl findet. Rauschen ist als graues Kreuz gezeichnet.',
			chartSteps:
				'Karte von GPS-Punkten in einem Park. DBSCAN beschriftet die Punkte nacheinander; noch nicht erreichte Punkte sind grau und hohl.',
			fix: 'Punkt {i}, {x} km östlich, {y} km nördlich: {kind}',
			kindCore: 'Kernpunkt',
			kindBorder: 'Randpunkt',
			kindNoise: 'Rauschen',
			hintPick:
				'Klick auf einen Punkt oder wechsle mit den Pfeiltasten zwischen den Punkten, um seinen ε-Kreis zu zeichnen.',
			hintNone: 'Kein Punkt gewählt.',
			picked: 'Punkt {i}: {n} Punkte innerhalb von ε (er selbst mitgezählt) → {kind}.',
			pickedCore: 'Das sind mindestens {m}, also ist er ein Kernpunkt.',
			pickedBorder:
				'Das sind weniger als {m}, aber ein Kernpunkt liegt innerhalb von ε, also ist er ein Randpunkt.',
			pickedNoise:
				'Das sind weniger als {m} und kein Kernpunkt liegt innerhalb von ε, also ist er Rauschen.',
			legCore: 'Kernpunkt',
			legBorder: 'Randpunkt',
			legNoise: 'Rauschen',
			legOpen: 'noch nicht erreicht',
			legNote: 'Farbe und Form = Cluster',
			clusters: 'Cluster',
			noise: 'Rauschpunkte',
			cores: 'Kernpunkte',
			metric: 'Adjusted Rand Index (1 = die wahren Wege)',
			metricGroups: 'Adjusted Rand Index (1 = die wahren Gruppen)',
			kmeans: 'K-Means (k = 2)',
			capStart: 'Drück auf Start: DBSCAN beginnt beim ersten Kernpunkt, den es findet.',
			capSeed: 'Cluster {c} beginnt an einem Kernpunkt.',
			capCore: 'Ein Kernpunkt kommt zu Cluster {c}; seine Nachbarn folgen.',
			capBorder:
				'Ein Randpunkt kommt zu Cluster {c}: wenige Nachbarn, aber direkt neben einem Kernpunkt.',
			capNoise: 'Übrig: Kein Kernpunkt erreicht diesen Punkt. Rauschen.',
			capDone: 'Fertig: {c} Cluster, {n} Rauschpunkte.',
			stepCount: '{i} von {n} Punkten beschriftet',
			kdist: 'k-Distanz-Diagramm',
			kdistChart:
				'Liniendiagramm: Abstand jedes Punkts zu seinem Mindestanzahl-ten nächsten Punkt, aufsteigend sortiert, mit einer waagerechten Linie bei deinem ε.',
			kdistX: 'Punkte, sortiert',
			kdistY: 'Abstand (km)',
			kdistNote:
				'Punkte unter der ε-Linie sind Kernpunkte ({n} von {total}). Das Knie, wo die Kurve steil ansteigt, deutet auf ein passendes ε.',
			exPaths: 'Zwei Wege',
			exDensities: 'Unterschiedliche Dichte',
			scenarioPaths:
				'GPS-Punkte entlang zweier geschwungener Wege in einem Park, dazu verstreute Punkte.',
			scenarioDensities:
				'Ein voller Spielplatz direkt neben einer Café-Terrasse, eine weite Wiese mit weniger Leuten und verstreute Punkte. Findet ein einziges ε alle drei?',
			bestEps: 'Bestes einzelnes ε (Mindestanzahl {m})',
			sweep: 'Übereinstimmung für jedes ε (Mindestanzahl {m})',
			sweepChart:
				'Liniendiagramm des Adjusted Rand Index von DBSCAN gegen ε bei deiner Mindestanzahl, mit deinem ε markiert.',
			sweepY: 'Adj. Rand Index',
			sweepNote:
				'Das Beste, was ein einzelnes ε hier erreicht, ist {best}, bei ε = {eps}. Kleines ε hält Spielplatz und Café getrennt, erklärt die Wiese aber zu Rauschen; großes ε hält die Wiese zusammen, verschmilzt aber die beiden.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let example = $state<Example>('paths');
	const ex = $derived(EXAMPLES[example]);
	const groups = $derived(ex.groups);
	const X = $derived(ex.fixes.map((p) => [p.x, p.y]));
	const N = $derived(X.length);
	const XD = $derived(ex.bounds[0]);
	const YD = $derived(ex.bounds[1]);
	const kmAri = adjustedRandIndex(
		fitKMeans(
			pathFixes.map((p) => [p.x, p.y]),
			2,
			{ seed: 0, nInit: 10 }
		).labels,
		pathFixGroups
	);
	/** Point indices ordered left to right, for arrow-key navigation. */
	const order = $derived(X.map((_, i) => i).sort((a, b) => X[a][0] - X[b][0] || X[a][1] - X[b][1]));

	let mode = $state<'manual' | 'model'>('manual');
	let eps = $state(EXAMPLES.paths.eps);
	let minSamples = $state(EXAMPLES.paths.min);

	const exampleOptions = $derived([
		{ value: 'paths' as const, label: L.exPaths },
		{ value: 'densities' as const, label: L.exDensities }
	]);
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}

	/** Densities example: agreement with the true groups for every ε, at the current minimum. */
	const sweep = $derived(
		example === 'densities'
			? EPS_GRID.map((e) => adjustedRandIndex(dbscan(X, e, minSamples).labels, groups))
			: []
	);
	const sweepBest = $derived.by(() => {
		let b = 0;
		sweep.forEach((v, i) => {
			if (v > sweep[b] + 1e-12) b = i;
		});
		return { ari: sweep[b] ?? NaN, eps: EPS_GRID[b] };
	});
	let selected = $state<number | null>(null);
	const stepper = new Stepper({ interval: 90 });
	$effect(() => () => stepper.pause());

	const result = $derived(dbscan(X, eps, minSamples));
	const events = $derived(dbscanEvents(X, eps, minSamples));
	const hood = $derived(epsNeighborhoods(X, eps));
	const kd = $derived(kDistances(X, minSamples));
	const kdSorted = $derived([...kd].sort((a, b) => a - b));
	const nCore = $derived(result.kinds.filter((k) => k === 'core').length);

	// Algorithm mode: step i shows the first i events.
	$effect(() => {
		const n = events.length;
		untrack(() => stepper.load(n + 1, { play: false }));
	});
	$effect(() => {
		if (mode !== 'model') untrack(() => stepper.pause());
	});
	const step = $derived(stepper.index);
	const current = $derived(mode === 'model' && step > 0 ? events[step - 1] : null);

	interface View {
		label: number | null;
		kind: 'core' | 'border' | 'noise' | null;
	}
	const view = $derived.by<View[]>(() => {
		if (mode === 'manual')
			return result.labels.map((label, i) => ({ label, kind: result.kinds[i] }));
		const v: View[] = X.map(() => ({ label: null, kind: null }));
		for (let s = 0; s < step; s++) {
			const e = events[s];
			v[e.index] = { label: e.label, kind: e.kind };
		}
		return v;
	});
	const viewLabels = $derived(view.map((v) => v.label ?? -1));
	const yourAri = $derived(adjustedRandIndex(viewLabels, groups));
	const nClusters = $derived(new Set(viewLabels.filter((l) => l >= 0)).size);
	const nNoise = $derived(view.filter((v) => v.kind === 'noise').length);
	const labelled = $derived(view.filter((v) => v.label !== null).length);

	const circleAt = $derived(mode === 'manual' ? selected : (current?.index ?? null));
	const selNeighbours = $derived(selected === null ? 0 : hood[selected].length);
	const selKind = $derived(selected === null ? null : result.kinds[selected]);

	const caption = $derived.by(() => {
		if (!current) return step === 0 ? L.capStart : '';
		const first = step === 1 || events[step - 2].label !== current.label;
		if (current.kind === 'noise') return L.capNoise;
		if (current.kind === 'core')
			return fill(first ? L.capSeed : L.capCore, { c: current.label + 1 });
		return fill(L.capBorder, { c: current.label + 1 });
	});
	const finished = $derived(mode === 'model' && step === events.length && events.length > 0);

	const kindName = (k: 'core' | 'border' | 'noise') =>
		k === 'core' ? L.kindCore : k === 'border' ? L.kindBorder : L.kindNoise;

	function reset() {
		stepper.pause();
		eps = ex.eps;
		minSamples = ex.min;
		selected = null;
		stepper.load(events.length + 1, { play: false });
	}

	// Plot geometry: equal km per pixel on both axes, so ε circles are true circles.
	const ASPECT = $derived((XD[1] - XD[0]) / (YD[1] - YD[0]));
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round((Math.max(boxWidth, 280) - 68) / ASPECT + 60));

	const clusterColor = (c: number) => `var(--series-${(c % 8) + 1})`;
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);

	let els: (SVGGElement | null)[] = $state([]);
	function onKey(e: KeyboardEvent, i: number) {
		if (e.key === 'Enter' || e.key === ' ') {
			e.preventDefault();
			selected = i;
			return;
		}
		const dir =
			e.key === 'ArrowRight' || e.key === 'ArrowUp'
				? 1
				: e.key === 'ArrowLeft' || e.key === 'ArrowDown'
					? -1
					: 0;
		if (!dir) return;
		e.preventDefault();
		const pos = order.indexOf(i) + dir;
		if (pos < 0 || pos >= N) return;
		selected = order[pos];
		els[order[pos]]?.focus();
	}
	const tabbable = $derived(selected ?? order[0]);
	const fmtKm = (v: number) => fmt(lang, v, 2);
</script>

{#snippet mark(c: number, kind: 'core' | 'border' | null, cx: number, cy: number)}
	{@const r = 4.6}
	{@const col = clusterColor(c)}
	{@const shape = c % 3}
	{@const hollow = kind === 'border'}
	{#if shape === 0}
		<circle class="pt" class:hollow style:--c={col} {cx} {cy} r={r + 0.4} />
	{:else if shape === 1}
		<rect
			class="pt"
			class:hollow
			style:--c={col}
			x={cx - r}
			y={cy - r}
			width={2 * r}
			height={2 * r}
		/>
	{:else}
		<path
			class="pt"
			class:hollow
			style:--c={col}
			d="M{cx},{cy - r - 1.5}L{cx + r + 1.5},{cy + r}L{cx - r - 1.5},{cy + r}Z"
		/>
	{/if}
{/snippet}

{#snippet cross(cx: number, cy: number)}
	<path
		class="cross"
		d="M{cx - 3.5},{cy - 3.5}L{cx + 3.5},{cy + 3.5}M{cx - 3.5},{cy + 3.5}L{cx + 3.5},{cy - 3.5}"
	/>
{/snippet}

{#snippet glyph(i: number, cx: number, cy: number)}
	{@const v = view[i]}
	{#if v.label === null}
		<circle class="open" {cx} {cy} r="4" />
	{:else if v.kind === 'noise'}
		{@render cross(cx, cy)}
	{:else}
		{@render mark(v.label, v.kind, cx, cy)}
	{/if}
{/snippet}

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
			{example === 'densities' ? L.scenarioDensities : L.scenarioPaths}
		</p>
	</div>
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	<div class="controls">
		<Slider
			label={L.eps}
			bind:value={eps}
			min={0.05}
			max={0.5}
			step={0.01}
			format={(v) => fmt(lang, v, 2)}
		/>
		<Slider
			label={L.minSamples}
			bind:value={minSamples}
			min={2}
			max={10}
			step={1}
			format={(v) => String(v)}
		/>
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	</div>
	{#if mode === 'model'}<PlayControls {stepper} />{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={mode === 'model' ? L.chartSteps : L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const unit = Math.min(innerWidth / (XD[1] - XD[0]), innerHeight / (YD[1] - YD[0]))}
					{@const x = scaleLinear()
						.domain(XD)
						.range([0, unit * (XD[1] - XD[0])])}
					{@const y = scaleLinear()
						.domain(YD)
						.range([unit * (YD[1] - YD[0]), 0])}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid ticks={5} format={fmtKm} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtKm} />
					{#if circleAt !== null}
						<circle class="reach" cx={x(X[circleAt][0])} cy={y(X[circleAt][1])} r={eps * unit} />
					{/if}
					{#each X as p, i (i)}
						{#if mode === 'manual'}
							<g
								bind:this={els[i]}
								class="hit"
								role="button"
								tabindex={i === tabbable ? 0 : -1}
								aria-pressed={selected === i}
								aria-label={fill(L.fix, {
									i: i + 1,
									x: fmtKm(p[0]),
									y: fmtKm(p[1]),
									kind: kindName(result.kinds[i])
								})}
								onclick={() => (selected = i)}
								onkeydown={(e) => onKey(e, i)}
							>
								<circle class="target" cx={x(p[0])} cy={y(p[1])} r="9" />
								{@render glyph(i, x(p[0]), y(p[1]))}
								{#if selected === i}<circle class="sel" cx={x(p[0])} cy={y(p[1])} r="9" />{/if}
							</g>
						{:else}
							<g class:now={current?.index === i}>
								{@render glyph(i, x(p[0]), y(p[1]))}
							</g>
							{#if current?.index === i}
								<circle class="sel" cx={x(p[0])} cy={y(p[1])} r="9" />
							{/if}
						{/if}
					{/each}
				{/snippet}
			</Chart>
			<ul class="legend">
				<li>
					<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
						><circle class="pt" r="5" style="--c: var(--series-1)" /></svg
					>{L.legCore}
				</li>
				<li>
					<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
						><circle class="pt hollow" r="5" style="--c: var(--series-1)" /></svg
					>{L.legBorder}
				</li>
				<li>
					<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true">
						{@render cross(0, 0)}
					</svg>{L.legNoise}
				</li>
				{#if mode === 'model'}
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
							><circle class="open" r="4" /></svg
						>{L.legOpen}
					</li>
				{/if}
				<li class="note">{L.legNote}</li>
			</ul>
			{#if mode === 'manual'}
				<p class="hint" role="status">
					{#if selected === null}
						{L.hintPick}
					{:else}
						{fill(L.picked, {
							i: selected + 1,
							n: selNeighbours,
							kind: selKind ? kindName(selKind) : ''
						})}
						{selKind === 'core'
							? fill(L.pickedCore, { m: minSamples })
							: selKind === 'border'
								? fill(L.pickedBorder, { m: minSamples })
								: fill(L.pickedNoise, { m: minSamples })}
					{/if}
				</p>
			{:else}
				<p class="hint" role="status">
					<strong>{caption}</strong>
					{#if finished}{fill(L.capDone, { c: nClusters, n: nNoise })}{/if}
					<span class="tabular">({fill(L.stepCount, { i: labelled, n: N })})</span>
				</p>
			{/if}
		</div>

		<div class="readout">
			<Scoreboard
				metric={example === 'densities' ? L.metricGroups : L.metric}
				yours={yourAri}
				yoursLabel={mode === 'model' ? t(lang, 'fit.current') : undefined}
				yoursColor={mode === 'model' ? 'var(--series-2)' : undefined}
				best={example === 'densities' ? sweepBest.ari : kmAri}
				bestLabel={example === 'densities' ? fill(L.bestEps, { m: minSamples }) : L.kmeans}
				higherIsBetter
				matchedText=""
				showGap={false}
				format={(v) => fmt(lang, v, 2)}
			/>
			<dl class="stats tabular">
				<div>
					<dt>{L.clusters}</dt>
					<dd>{nClusters}</dd>
				</div>
				<div>
					<dt>{L.noise}</dt>
					<dd>{nNoise}</dd>
				</div>
				<div>
					<dt>{L.cores}</dt>
					<dd>{nCore}</dd>
				</div>
			</dl>
			{#if example === 'densities'}
				<p class="label">{fill(L.sweep, { m: minSamples })}</p>
				<Chart
					label={L.sweepChart}
					height={150}
					margin={{ top: 8, right: 10, bottom: 34, left: 44 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear()
							.domain([EPS_GRID[0], EPS_GRID.at(-1)!])
							.range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
						<AxisY
							scale={sy}
							{innerWidth}
							ticks={3}
							label={L.sweepY}
							format={(v) => fmt(lang, v, 1)}
						/>
						<AxisX scale={sx} {innerHeight} ticks={4} label="ε (km)" format={fmtKm} />
						<Line
							points={sweep.map((v, i) => ({ x: EPS_GRID[i], y: v }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-1)"
						/>
						<line class="epsmark" x1={sx(eps)} x2={sx(eps)} y1={0} y2={innerHeight} />
						<circle class="best" cx={sx(sweepBest.eps)} cy={sy(sweepBest.ari)} r="4.5" />
					{/snippet}
				</Chart>
				<p class="note">
					{fill(L.sweepNote, { best: fmt(lang, sweepBest.ari, 2), eps: fmtKm(sweepBest.eps) })}
				</p>
			{/if}
			<p class="label">{L.kdist}</p>
			<Chart label={L.kdistChart} height={170} margin={{ top: 8, right: 10, bottom: 34, left: 44 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const top = Math.max(0.6, Math.ceil(Math.max(...kdSorted) * 10) / 10)}
					{@const sx = scaleLinear()
						.domain([0, N - 1])
						.range([0, innerWidth])}
					{@const sy = scaleLinear().domain([0, top]).range([innerHeight, 0]).clamp(true)}
					<AxisY scale={sy} {innerWidth} ticks={4} label={L.kdistY} format={fmtKm} />
					<AxisX scale={sx} {innerHeight} ticks={4} label={L.kdistX} />
					<Line
						points={kdSorted.map((v, i) => ({ x: i, y: v }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-1)"
					/>
					<RuleY value={eps} yScale={sy} {innerWidth} label="ε" color="var(--series-2)" dashed />
				{/snippet}
			</Chart>
			<p class="note">{fill(L.kdistNote, { n: nCore, total: N })}</p>
		</div>
	</div>
</div>

<PythonPanel
	code={python({
		x: ex.fixes.map((p) => p.x),
		y: ex.fixes.map((p) => p.y),
		groups,
		eps,
		minSamples,
		densities: example === 'densities'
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
	.epsmark {
		stroke: var(--series-2);
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
	}
	.best {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1;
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
		margin: 0;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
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
		min-height: 2.6em;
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
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.pt.hollow {
		fill: var(--surface);
		stroke: var(--c);
		stroke-width: 2;
	}
	.cross {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.6;
		stroke-linecap: round;
	}
	.open {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 1.2;
		opacity: 0.7;
	}
	.target {
		fill: transparent;
	}
	.hit {
		cursor: pointer;
		outline: none;
	}
	.sel {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
	}
	.hit:focus-visible .target {
		stroke: var(--accent);
		stroke-width: 2.5;
	}
	.reach {
		fill: color-mix(in srgb, var(--ink) 7%, transparent);
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 5 4;
		pointer-events: none;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.stats {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1.25rem;
		margin: 0;
	}
	.stats div {
		display: flex;
		gap: 0.4rem;
		align-items: baseline;
	}
	.stats dt {
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.stats dd {
		margin: 0;
		font-weight: 700;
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
