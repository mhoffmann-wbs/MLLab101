<script lang="ts">
	import { scaleLinear } from 'd3';
	import { untrack } from 'svelte';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		fitSvm,
		functionalMargins,
		marginWidth,
		svmLinear,
		svmObjective,
		type SvmModel
	} from '#lib/ml/svm.ts';
	import type { LinearModel } from '#lib/ml/linear.ts';
	import { pointsToXY } from '#lib/ml/metrics.ts';
	import { BLEND_BOUNDS, blendOutlier, blends } from '#lib/data/blends.ts';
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
	import Kernel from './Kernel.svelte';

	const START_HANDLES: Point[] = [
		{ x: 6.5, y: 8.5 },
		{ x: 2.5, y: 3 }
	];
	const START_WIDTH = 1.5;
	const WIDTH_RANGE = [0.2, 7] as const;
	/** Large C = (practically) the hard margin. */
	const HARD_C = 1000;
	/** log10 of C for the slider and the sweep. */
	const LOGC_RANGE = [-2, 2] as const;
	const SWEEP = Array.from({ length: 25 }, (_, i) => 10 ** (LOGC_RANGE[0] + (i * 4) / 24));
	/** Tolerance in functional-margin units: a point within it of the band edge counts as on the edge. */
	const EPS = 0.03;
	const [XD, YD] = BLEND_BOUNDS;

	const text = {
		en: {
			exLinear: 'Coffee blends',
			exKernel: 'Moons (RBF kernel)',
			scenarioLinear: '40 coffees of two blends, scored for sweetness and bitterness.',
			scenarioKernel:
				'Two interleaving half moons that no straight line can separate: 80 training points and 100 test points.',
			outlier: 'Awkward sample',
			outOff: 'off',
			outOn: 'add an outlier',
			width: 'Band width',
			c: 'C (penalty per violation)',
			hint: 'Drag the two round handles to move the centre line, and use the slider for the width of the band. The arrow points to the espresso side.',
			flip: 'Swap the sides',
			xAxis: 'Sweetness',
			yAxis: 'Bitterness',
			chart:
				'Scatter plot of sweetness against bitterness for two coffee blends, with the band between two dashed margin lines and the support vectors circled.',
			handle: 'Handle of your centre line at sweetness {x}, bitterness {y}',
			legA: 'morning blend',
			legB: 'espresso blend (squares)',
			legYours: 'your band',
			legModel: 'algorithm’s band',
			legBand: 'band (street)',
			marginW: 'Margin width',
			objective: 'Objective ½‖w‖² + C·Σ hinge',
			violations: 'Points on or inside the band, or on the wrong side: {n}',
			svs: 'Support vectors (circled): {n}',
			wrong: 'Wrong side: {n}',
			noViolations: 'No point inside the band. Now make it as wide as you can.',
			hasViolations:
				'The band is only valid when no point is inside it. Narrow it or move the line, then the width counts.',
			eq: 'f(x) = {b} {w1}·sweet {w2}·bitter, ‖w‖ = {nw}, width 2/‖w‖ = {mw}',
			sweepC: 'C of this step',
			sweepW: 'Margin width',
			sweepN: 'Support vectors',
			widthChart: 'Line chart of the fitted margin width against C on a logarithmic axis.',
			svChart: 'Line chart of the number of support vectors against C on a logarithmic axis.',
			note: 'Squares are espresso, circles morning blend. Circled points are the support vectors: they lie on or inside the band’s edges. A dashed ring marks a wrong-side point.',
			outlierNote:
				'The outlier is an espresso sample that tastes like the morning blend. No error-free band exists any more, so C decides how much one violation may cost.'
		},
		de: {
			exLinear: 'Kaffeesorten',
			exKernel: 'Halbmonde (RBF-Kernel)',
			scenarioLinear: '40 Kaffees zweier Sorten, bewertet nach Süße und Bitterkeit.',
			scenarioKernel:
				'Zwei ineinandergreifende Halbmonde, die keine Gerade trennen kann: 80 Trainingspunkte und 100 Testpunkte.',
			outlier: 'Schwieriger Messwert',
			outOff: 'aus',
			outOn: 'Ausreißer hinzufügen',
			width: 'Breite des Bandes',
			c: 'C (Strafe pro Verletzung)',
			hint: 'Zieh die beiden runden Griffe, um die Mittellinie zu verschieben, und stell mit dem Regler die Breite des Bandes ein. Der Pfeil zeigt zur Espresso-Seite.',
			flip: 'Seiten tauschen',
			xAxis: 'Süße',
			yAxis: 'Bitterkeit',
			chart:
				'Streudiagramm von Süße gegen Bitterkeit für zwei Kaffeesorten, mit dem Band zwischen zwei gestrichelten Rand-Linien und eingekreisten Stützvektoren.',
			handle: 'Griff deiner Mittellinie bei Süße {x}, Bitterkeit {y}',
			legA: 'Morgenmischung',
			legB: 'Espresso-Mischung (Quadrate)',
			legYours: 'dein Band',
			legModel: 'Band des Algorithmus',
			legBand: 'Band (Straße)',
			marginW: 'Breite des Randes',
			objective: 'Zielfunktion ½‖w‖² + C·Σ Hinge',
			violations: 'Punkte auf oder im Band oder auf der falschen Seite: {n}',
			svs: 'Stützvektoren (eingekreist): {n}',
			wrong: 'Falsche Seite: {n}',
			noViolations: 'Kein Punkt im Band. Jetzt mach es so breit wie möglich.',
			hasViolations:
				'Das Band gilt nur, wenn kein Punkt darin liegt. Mach es schmaler oder verschieb die Linie, dann zählt die Breite.',
			eq: 'f(x) = {b} {w1}·Süße {w2}·Bitterkeit, ‖w‖ = {nw}, Breite 2/‖w‖ = {mw}',
			sweepC: 'C in diesem Schritt',
			sweepW: 'Breite des Randes',
			sweepN: 'Stützvektoren',
			widthChart:
				'Liniendiagramm der angepassten Randbreite gegen C auf einer logarithmischen Achse.',
			svChart:
				'Liniendiagramm der Anzahl der Stützvektoren gegen C auf einer logarithmischen Achse.',
			note: 'Quadrate sind Espresso, Kreise die Morgenmischung. Eingekreiste Punkte sind die Stützvektoren: Sie liegen auf oder in den Rändern des Bandes. Ein gestrichelter Ring markiert einen Punkt auf der falschen Seite.',
			outlierNote:
				'Der Ausreißer ist eine Espresso-Probe, die wie die Morgenmischung schmeckt. Ein fehlerfreies Band gibt es nicht mehr, also entscheidet C, wie teuer eine Verletzung ist.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const uid = $props.id();

	let example = $state<'linear' | 'kernel'>('linear');
	let kernelCode = $state('');
	const exampleOptions = $derived([
		{ value: 'linear' as const, label: L.exLinear },
		{ value: 'kernel' as const, label: L.exKernel }
	]);
	function setExample(next: 'linear' | 'kernel') {
		if (next === example) return;
		example = next;
		reset();
		mode = 'manual';
	}

	let mode = $state<'manual' | 'model'>('manual');
	let outlier = $state<'off' | 'on'>('off');
	let handles = $state<Point[]>(START_HANDLES.map((p) => ({ ...p })));
	let width = $state(START_WIDTH);
	let logC = $state(0);
	const stepper = new Stepper({ interval: 220 });

	const data = $derived(outlier === 'on' ? [...blends, blendOutlier] : blends);
	const xy = $derived(pointsToXY(data));
	const X = $derived(xy.X);
	const y = $derived(xy.y);
	const manualC = $derived(outlier === 'on' ? 10 ** logC : HARD_C);

	const fit = (C: number): { model: SvmModel; lin: LinearModel } => {
		const model = fitSvm(X, y, { C });
		return { model, lin: svmLinear(model) };
	};
	const sweep = $derived(SWEEP.map((C) => fit(C)));
	const sweepNow = $derived(sweep[Math.min(stepper.index, sweep.length - 1)]);
	const sweepC = $derived(SWEEP[Math.min(stepper.index, SWEEP.length - 1)]);
	const manualFit = $derived(fit(manualC));

	/**
	 * Centre line through both handles; its normal (left of p1 → p2) points to class 1.
	 * The margin lines f = ±1 lie width/2 either side, so ‖w‖ = 2/width and f(p1) = 0.
	 */
	function modelFrom(h: Point[], wd: number): LinearModel {
		const dx = h[1].x - h[0].x;
		const dy = h[1].y - h[0].y;
		const len = Math.hypot(dx, dy) || 1;
		const k = 2 / wd;
		const w = [(-dy / len) * k, (dx / len) * k];
		return { weights: w, intercept: -(w[0] * h[0].x + w[1] * h[0].y) };
	}
	const yours = $derived(modelFrom(handles, width));

	const showModel = $derived(mode === 'model');
	const C = $derived(showModel ? sweepC : manualC);
	const algo = $derived(showModel ? sweepNow : manualFit);
	const shown = $derived(showModel ? algo.lin : yours);
	const margins = $derived(functionalMargins(shown, X, y));
	const yourMargins = $derived(functionalMargins(yours, X, y));
	const violations = (ms: number[]) => ms.filter((m) => m < 1 - EPS).length;
	const nViol = $derived(violations(margins));
	const nWrong = $derived(margins.filter((m) => m < 0).length);
	const supportSet = $derived(
		showModel
			? new Set(algo.model.supportIndices)
			: new Set(margins.flatMap((m, i) => (m <= 1 + EPS ? [i] : [])))
	);
	const yourValid = $derived(violations(yourMargins) === 0);
	const hardWidth = $derived(marginWidth(fit(HARD_C).lin));

	const yourObj = $derived(svmObjective(yours, X, y, C));
	const algoObj = $derived(svmObjective(algo.lin, X, y, C));
	const stripColor = $derived(showModel ? 'var(--series-2)' : 'var(--series-3)');

	function setHandles(next: Point[]) {
		if (Math.hypot(next[0].x - next[1].x, next[0].y - next[1].y) < 0.3) return;
		handles = next;
	}
	const flip = () => (handles = [handles[1], handles[0]]);

	$effect(() => {
		untrack(() => stepper.load(SWEEP.length, { play: false }));
		return () => stepper.pause();
	});

	function reset() {
		stepper.pause();
		handles = START_HANDLES.map((p) => ({ ...p }));
		width = START_WIDTH;
		logC = 0;
		stepper.load(SWEEP.length, { play: false });
	}

	/** The line f(x) = level, as two points far outside the plot (clipped by the plot's clip path). */
	function levelLine(m: LinearModel, level: number): Point[] {
		const [w1, w2] = m.weights;
		const n2 = w1 * w1 + w2 * w2 || 1;
		const k = (level - m.intercept) / n2;
		const px = w1 * k;
		const py = w2 * k;
		const nw = Math.sqrt(n2);
		const dx = -w2 / nw;
		const dy = w1 / nw;
		return [
			{ x: px - dx * 40, y: py - dy * 40 },
			{ x: px + dx * 40, y: py + dy * 40 }
		];
	}

	/** Midpoint of the centre line (nearest to the middle of the plot) and the unit normal to class 1. */
	const arrow = $derived.by(() => {
		const [w1, w2] = yours.weights;
		const n2 = w1 * w1 + w2 * w2;
		const cx = (XD[0] + XD[1]) / 2;
		const cy = (YD[0] + YD[1]) / 2;
		const d = (yours.intercept + w1 * cx + w2 * cy) / n2;
		const nw = Math.sqrt(n2);
		return { x: cx - w1 * d, y: cy - w2 * d, ux: w1 / nw, uy: w2 / nw };
	});

	function arrowPath(
		a: { x: number; y: number; ux: number; uy: number },
		sx: (v: number) => number,
		sy: (v: number) => number
	): string {
		const px = sx(a.x);
		const py = sy(a.y);
		const ux = a.ux;
		const uy = -a.uy;
		const tx = px + ux * 28;
		const ty = py + uy * 28;
		const f = (n: number) => n.toFixed(1);
		return (
			`M${f(px)},${f(py)}L${f(tx)},${f(ty)}` +
			`M${f(tx - ux * 7 - uy * 5)},${f(ty - uy * 7 + ux * 5)}L${f(tx)},${f(ty)}` +
			`L${f(tx - ux * 7 + uy * 5)},${f(ty - uy * 7 - ux * 5)}`
		);
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 300), 460)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const outlierOptions = $derived([
		{ value: 'off' as const, label: L.outOff },
		{ value: 'on' as const, label: L.outOn }
	]);
	const legendItems = $derived([
		{ label: L.legA, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legB, color: 'var(--series-2)', kind: 'dot' as const },
		{
			label: showModel ? L.legModel : L.legYours,
			color: stripColor
		},
		...(showModel ? [{ label: L.legYours, color: 'var(--series-3)', dashed: true }] : [])
	]);
	const fmt1 = (v: number) => fmt(lang, v, 2);
	const fmtObj = (v: number) => fmt(lang, v, 2);
	const fmtC = (v: number) =>
		v >= 1 ? fmt(lang, v, v >= 10 ? 0 : 1) : fmt(lang, v, v >= 0.1 ? 2 : 3);
	const sign = (v: number) => (v < 0 ? '−' : '+') + ' ' + fmt(lang, Math.abs(v), 2);
	const logTick = (v: number) => fmtC(10 ** v);
	const norm = (m: LinearModel) => Math.hypot(...m.weights);

	const sweepX = scaleLinear().domain(LOGC_RANGE);
	const maxW = $derived(Math.max(...sweep.map((s) => marginWidth(s.lin))));
	const maxN = $derived(Math.max(...sweep.map((s) => s.model.supportIndices.length)));
</script>

{#snippet sweepChart(
	label: string,
	values: number[],
	top: number,
	title: string,
	fmtY: (v: number) => string
)}
	<Chart {label} height={130} margin={{ top: 8, right: 10, bottom: 30, left: 38 }}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const sx = sweepX.copy().range([0, innerWidth])}
			{@const sy = scaleLinear().domain([0, top]).range([innerHeight, 0])}
			<AxisY scale={sy} {innerWidth} ticks={3} format={fmtY} />
			<AxisX scale={sx} {innerHeight} tickValues={[-2, -1, 0, 1, 2]} format={logTick} label="C" />
			<Line
				points={values.map((v, i) => ({ x: LOGC_RANGE[0] + (i * 4) / 24, y: v }))}
				xScale={sx}
				yScale={sy}
				color="var(--series-2)"
			/>
			<circle
				cx={sx(Math.log10(sweepC))}
				cy={sy(values[Math.min(stepper.index, values.length - 1)])}
				r="4.5"
				fill="var(--series-2)"
				stroke="var(--surface)"
			/>
		{/snippet}
	</Chart>
	<p class="note">{title}</p>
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
		<p class="note scenario">{example === 'kernel' ? L.scenarioKernel : L.scenarioLinear}</p>
	</div>
	{#if example === 'kernel'}
		<Kernel bind:code={kernelCode} />
	{:else}
		<div class="top">
			<div class="field">
				<span class="label">{t(lang, 'fit.mode')}</span>
				<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
			</div>
			<div class="field">
				<span class="label">{L.outlier}</span>
				<SegmentedControl label={L.outlier} options={outlierOptions} bind:value={outlier} />
			</div>
		</div>

		{#if mode === 'manual'}
			<div class="controls">
				<Slider
					label={L.width}
					bind:value={width}
					min={WIDTH_RANGE[0]}
					max={WIDTH_RANGE[1]}
					step={0.05}
					format={fmt1}
				/>
				{#if outlier === 'on'}
					<Slider
						label={L.c}
						bind:value={logC}
						min={LOGC_RANGE[0]}
						max={LOGC_RANGE[1]}
						step={0.05}
						format={(v) => fmtC(10 ** v)}
					/>
				{/if}
				<div class="buttons">
					<Button onclick={flip}>{L.flip}</Button>
				</div>
			</div>
		{:else}
			<PlayControls {stepper} />
		{/if}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={L.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(XD).range([0, innerWidth])}
						{@const yS = scaleLinear().domain(YD).range([innerHeight, 0])}
						{@const toScreen = (pts: Point[]) =>
							pts.map((p) => `${x(p.x).toFixed(1)},${yS(p.y).toFixed(1)}`).join(' ')}
						<clipPath id="svm-clip-{uid}"><rect width={innerWidth} height={innerHeight} /></clipPath
						>
						<AxisY scale={yS} {innerWidth} label={L.yAxis} grid ticks={5} />
						<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={5} />
						<g clip-path="url(#svm-clip-{uid})">
							<polygon
								class="band"
								style:fill={stripColor}
								points={toScreen([...levelLine(shown, -1), ...levelLine(shown, 1).reverse()])}
							/>
							<Line
								points={levelLine(shown, -1)}
								xScale={x}
								yScale={yS}
								color={stripColor}
								dashed
								width={1.8}
							/>
							<Line
								points={levelLine(shown, 1)}
								xScale={x}
								yScale={yS}
								color={stripColor}
								dashed
								width={1.8}
							/>
							<Line
								points={levelLine(shown, 0)}
								xScale={x}
								yScale={yS}
								color={stripColor}
								width={2.5}
							/>
							{#if showModel}
								<Line
									points={levelLine(yours, 0)}
									xScale={x}
									yScale={yS}
									color="var(--series-3)"
									dashed
									width={2}
								/>
							{/if}
						</g>
						{#each data as d, i (i)}
							{#if margins[i] < 0}
								<circle class="wrong" cx={x(d.x1)} cy={yS(d.x2)} r="13" />
							{/if}
							{#if supportSet.has(i)}
								<circle class="sv" style:stroke={stripColor} cx={x(d.x1)} cy={yS(d.x2)} r="9" />
							{/if}
							{#if d.label === 1}
								<rect
									class="pt"
									x={x(d.x1) - 4.2}
									y={yS(d.x2) - 4.2}
									width="8.4"
									height="8.4"
									fill="var(--series-2)"
								/>
							{:else}
								<circle class="pt" cx={x(d.x1)} cy={yS(d.x2)} r="4.8" fill="var(--series-1)" />
							{/if}
						{/each}
						{#if mode === 'manual'}
							<path class="arrow" d={arrowPath(arrow, x, yS)} />
							<DraggablePoints
								bind:points={() => handles, setHandles}
								xScale={x}
								yScale={yS}
								{innerWidth}
								{innerHeight}
								stepX={0.05}
								stepY={0.05}
								radius={8}
								color="var(--series-3)"
								describe={(p) => fill(L.handle, { x: fmt(lang, p.x, 1), y: fmt(lang, p.y, 1) })}
							/>
						{/if}
					{/snippet}
				</Chart>
				{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
				<Legend items={legendItems} />
				<p class="note">{L.note}</p>
				{#if outlier === 'on'}<p class="note">{L.outlierNote}</p>{/if}
			</div>

			<div class="readout">
				{#if mode === 'manual' && outlier === 'off'}
					{#if yourValid}
						<Scoreboard
							metric={L.marginW}
							yours={marginWidth(yours)}
							best={hardWidth}
							format={fmt1}
							higherIsBetter
							tolerance={0.03}
						/>
						<p class="note">{L.noViolations}</p>
					{:else}
						<p class="note">{L.hasViolations}</p>
					{/if}
				{:else}
					<Scoreboard
						metric={L.objective}
						yoursLabel={showModel ? t(lang, 'fit.yours') : undefined}
						yours={yourObj}
						best={algoObj}
						format={fmtObj}
						tolerance={0.03}
					/>
					{#if showModel}<p class="note">{fill(L.sweepC, {})}: C = {fmtC(C)}</p>{/if}
				{/if}
				<p class="eq tabular">
					{fill(L.eq, {
						b: fmt(lang, shown.intercept, 2),
						w1: sign(shown.weights[0]),
						w2: sign(shown.weights[1]),
						nw: fmt(lang, norm(shown), 2),
						mw: fmt(lang, marginWidth(shown), 2)
					})}
				</p>
				<p class="note">{fill(L.violations, { n: nViol })}</p>
				<p class="note">{fill(L.svs, { n: supportSet.size })}</p>
				{#if nWrong > 0}<p class="note">{fill(L.wrong, { n: nWrong })}</p>{/if}
				{#if showModel}
					{@render sweepChart(
						L.widthChart,
						sweep.map((s) => marginWidth(s.lin)),
						Math.ceil(maxW),
						L.sweepW,
						(v) => fmt(lang, v, 0)
					)}
					{@render sweepChart(
						L.svChart,
						sweep.map((s) => s.model.supportIndices.length),
						Math.ceil(maxN),
						L.sweepN,
						(v) => fmt(lang, v, 0)
					)}
				{/if}
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={example === 'kernel'
		? kernelCode
		: python({
				points: data,
				C,
				w1: yours.weights[0],
				w2: yours.weights[1],
				intercept: yours.intercept,
				outlier: outlier === 'on'
			})}
/>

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
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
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
		stroke: var(--surface);
		stroke-width: 1;
	}
	.band {
		fill-opacity: 0.14;
	}
	.sv {
		fill: none;
		stroke-width: 2;
	}
	.wrong {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 3 2;
	}
	.arrow {
		fill: none;
		stroke: var(--series-3);
		stroke-width: 2;
		stroke-linecap: round;
		stroke-linejoin: round;
		pointer-events: none;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.eq {
		font-weight: 700;
		margin: 0.25rem 0 0;
		font-size: 0.9rem;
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
