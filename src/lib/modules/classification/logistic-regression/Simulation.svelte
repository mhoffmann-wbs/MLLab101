<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		fitLogistic,
		gradientDescentLogistic,
		logLossLogistic,
		predictLabel,
		predictProba,
		type LogisticModel
	} from '#lib/ml/logistic.ts';
	import { accuracy, pointsToXY } from '#lib/ml/metrics.ts';
	import { leaves, LENGTH_DOMAIN, WIDTH_DOMAIN } from '#lib/data/classes.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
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
	import ThreeClasses from './ThreeClasses.svelte';

	const START_HANDLES: Point[] = [
		{ x: 3.5, y: 6 },
		{ x: 8, y: 2 }
	];
	const START_STEEPNESS = 1;
	const STEEPNESS_RANGE = [0.2, 8] as const;
	const STEPS = 120;

	const text = {
		en: {
			steep: 'Steepness (‖w‖)',
			hint: 'Drag the two round handles to move the boundary. The side the arrow points to is variety B.',
			flip: 'Swap the sides',
			xAxis: 'Leaf length (cm)',
			yAxis: 'Leaf width (cm)',
			chart:
				'Scatter plot of leaf length against leaf width for two plant varieties, shaded by the probability of variety B, with your decision boundary and, after fitting, the algorithm’s.',
			handle: 'Handle of your boundary at length {x} cm, width {y} cm',
			legA: 'variety A',
			legB: 'variety B',
			legWrong: 'wrong side of the boundary',
			legYours: 'your boundary',
			legModel: 'algorithm',
			lr: 'Learning rate',
			restart: 'Start again from your model',
			logLoss: 'Mean log loss',
			acc: 'Accuracy',
			lossChart: 'Line chart of the mean log loss after each gradient-descent step.',
			loss: 'Log loss per step',
			stepAxis: 'step',
			equation: 'P(B) = σ({b} {w1}·length {w2}·width)',
			wrong: '{n} of {total} leaves lie on the wrong side.',
			shading: 'The shading shows P(variety B): blue means A, orange means B, white means 50 : 50.',
			exTwo: 'Two varieties',
			exThree: 'Three varieties',
			scenarioTwo: '28 leaves of two plant varieties, measured by length and width.',
			scenarioThree:
				'45 leaves of three varieties: A is small, B long and narrow, C wide. One score per variety, softmax turns the scores into probabilities.'
		},
		de: {
			steep: 'Steilheit (‖w‖)',
			hint: 'Zieh die beiden runden Griffe, um die Grenze zu verschieben. Auf der Seite, auf die der Pfeil zeigt, liegt Sorte B.',
			flip: 'Seiten tauschen',
			xAxis: 'Blattlänge (cm)',
			yAxis: 'Blattbreite (cm)',
			chart:
				'Streudiagramm von Blattlänge gegen Blattbreite für zwei Pflanzensorten, eingefärbt nach der Wahrscheinlichkeit für Sorte B, mit deiner Entscheidungsgrenze und nach dem Anpassen der des Algorithmus.',
			handle: 'Griff deiner Grenze bei Länge {x} cm, Breite {y} cm',
			legA: 'Sorte A',
			legB: 'Sorte B',
			legWrong: 'auf der falschen Seite der Grenze',
			legYours: 'deine Grenze',
			legModel: 'Algorithmus',
			lr: 'Lernrate',
			restart: 'Neu von deinem Modell starten',
			logLoss: 'Mittlerer Log-Loss',
			acc: 'Genauigkeit',
			lossChart: 'Liniendiagramm des mittleren Log-Loss nach jedem Schritt des Gradientenabstiegs.',
			loss: 'Log-Loss pro Schritt',
			stepAxis: 'Schritt',
			equation: 'P(B) = σ({b} {w1}·Länge {w2}·Breite)',
			wrong: '{n} von {total} Blättern liegen auf der falschen Seite.',
			shading: 'Die Färbung zeigt P(Sorte B): Blau steht für A, Orange für B, Weiß für 50 : 50.',
			exTwo: 'Zwei Sorten',
			exThree: 'Drei Sorten',
			scenarioTwo: '28 Blätter zweier Pflanzensorten, gemessen nach Länge und Breite.',
			scenarioThree:
				'45 Blätter dreier Sorten: A ist klein, B lang und schmal, C breit. Ein Score pro Sorte, Softmax macht daraus Wahrscheinlichkeiten.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const data = leaves();
	const { X, y } = pointsToXY(data);
	const best = fitLogistic(X, y);
	const bestLoss = logLossLogistic(best, X, y);
	const accOf = (m: LogisticModel) =>
		accuracy(
			y,
			X.map((r) => predictLabel(m, r))
		);
	const bestAcc = accOf(best);

	let example = $state<'two' | 'three'>('two');
	let threeCode = $state('');
	const exampleOptions = $derived([
		{ value: 'two' as const, label: L.exTwo },
		{ value: 'three' as const, label: L.exThree }
	]);
	function setExample(next: 'two' | 'three') {
		if (next === example) return;
		example = next;
		reset();
		mode = 'manual';
	}

	let mode = $state<'manual' | 'model'>('manual');
	let handles = $state<Point[]>(START_HANDLES.map((p) => ({ ...p })));
	let steepness = $state(START_STEEPNESS);
	let learningRate = $state(0.5);
	let path = $state<LogisticModel[]>([]);
	const stepper = new Stepper({ interval: 60 });

	/** The line through both handles; its normal (to the left of p1 → p2) points to variety B. */
	function modelFrom(h: Point[], k: number): LogisticModel {
		const dx = h[1].x - h[0].x;
		const dy = h[1].y - h[0].y;
		const len = Math.hypot(dx, dy) || 1;
		const w = [(-dy / len) * k, (dx / len) * k];
		return { weights: w, intercept: -(w[0] * h[0].x + w[1] * h[0].y) };
	}

	const yours = $derived(modelFrom(handles, steepness));
	const yourLoss = $derived(logLossLogistic(yours, X, y));
	const modelNow = $derived(path.length ? path[stepper.index] : null);
	const modelLoss = $derived(modelNow ? logLossLogistic(modelNow, X, y) : null);
	const losses = $derived(path.map((m) => logLossLogistic(m, X, y)));
	const showingModel = $derived(mode === 'model' && modelNow !== null);
	const shown = $derived(showingModel && modelNow ? modelNow : yours);
	const shownLoss = $derived(showingModel && modelLoss !== null ? modelLoss : yourLoss);
	const shownAcc = $derived(accOf(shown));
	const wrongCount = $derived(X.filter((r, i) => predictLabel(shown, r) !== y[i]).length);

	function setHandles(next: Point[]) {
		// two handles on top of each other have no direction; ignore that drag
		if (Math.hypot(next[0].x - next[1].x, next[0].y - next[1].y) < 0.3) return;
		handles = next;
	}

	function flip() {
		handles = [handles[1], handles[0]];
	}

	$effect(() => () => stepper.pause());

	function runFit() {
		path = gradientDescentLogistic(X, y, yours, { learningRate, steps: STEPS });
		stepper.load(path.length);
	}

	function reset() {
		stepper.pause();
		handles = START_HANDLES.map((p) => ({ ...p }));
		steepness = START_STEEPNESS;
		path = [];
		stepper.load(0, { play: false });
		learningRate = 0.5;
	}

	/** The boundary b + w·x = 0 clipped to the plot; null when it misses the plot. */
	function boundary(m: LogisticModel): Point[] {
		const [w1, w2] = m.weights;
		const [x0, x1] = LENGTH_DOMAIN;
		const [y0, y1] = WIDTH_DOMAIN;
		const pts: Point[] = [];
		if (Math.abs(w2) > 1e-9)
			for (const x of [x0, x1]) {
				const yy = -(m.intercept + w1 * x) / w2;
				if (yy >= y0 && yy <= y1) pts.push({ x, y: yy });
			}
		if (Math.abs(w1) > 1e-9)
			for (const yy of [y0, y1]) {
				const x = -(m.intercept + w2 * yy) / w1;
				if (x > x0 && x < x1) pts.push({ x, y: yy });
			}
		return pts.length >= 2 ? [pts[0], pts[pts.length - 1]] : [];
	}

	/** A short arrow from the middle of your boundary towards variety B. */
	const arrow = $derived.by(() => {
		const seg = boundary(yours);
		if (seg.length < 2) return null;
		const mx = (seg[0].x + seg[1].x) / 2;
		const my = (seg[0].y + seg[1].y) / 2;
		const k = Math.hypot(...yours.weights) || 1;
		return { x: mx, y: my, ux: yours.weights[0] / k, uy: yours.weights[1] / k };
	});

	/** Screen-space path of an arrow from the boundary towards variety B (y flips on screen). */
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
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: L.legA, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legB, color: 'var(--series-2)', kind: 'dot' as const },
		{ label: L.legWrong, color: 'var(--ink)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		...(showingModel ? [{ label: L.legModel, color: 'var(--series-2)' }] : [])
	]);
	const fmtLoss = (v: number) => fmt(lang, v, 3);
	const fmtAcc = (v: number) => `${fmt(lang, v * 100, 0)} %`;
	const sign = (v: number) => (v < 0 ? '−' : '+') + ' ' + fmt(lang, Math.abs(v), 2);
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
		<p class="note scenario">{example === 'three' ? L.scenarioThree : L.scenarioTwo}</p>
	</div>
	{#if example === 'three'}
		<ThreeClasses bind:code={threeCode} />
	{:else}
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>

		{#if mode === 'manual'}
			<div class="controls">
				<Slider
					label={L.steep}
					bind:value={steepness}
					min={STEEPNESS_RANGE[0]}
					max={STEEPNESS_RANGE[1]}
					step={0.1}
					format={(v) => fmt(lang, v, 1)}
				/>
				<div class="buttons">
					<Button onclick={flip}>{L.flip}</Button>
				</div>
			</div>
		{:else}
			<div class="controls">
				<Slider
					label={L.lr}
					bind:value={learningRate}
					min={0.05}
					max={2}
					step={0.05}
					format={(v) => fmt(lang, v, 2)}
				/>
				<div class="buttons">
					<Button variant="primary" onclick={runFit}
						>{path.length ? L.restart : t(lang, 'fit.run')}</Button
					>
				</div>
			</div>
			<PlayControls {stepper} />
		{/if}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={L.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(LENGTH_DOMAIN).range([0, innerWidth])}
						{@const yS = scaleLinear().domain(WIDTH_DOMAIN).range([innerHeight, 0])}
						<DecisionRegion
							probabilities={(px, py) => {
								const p = predictProba(shown, [px, py]);
								return [1 - p, p];
							}}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							boundary={false}
							cells={90}
							maxOpacity={0.3}
						/>
						<AxisY scale={yS} {innerWidth} label={L.yAxis} grid ticks={5} />
						<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} />
						<Line
							points={boundary(yours)}
							xScale={x}
							yScale={yS}
							color="var(--series-3)"
							dashed={mode === 'model'}
							width={2.5}
						/>
						{#if showingModel && modelNow}
							<Line
								points={boundary(modelNow)}
								xScale={x}
								yScale={yS}
								color="var(--series-2)"
								width={2.5}
							/>
						{/if}
						{#each data as d, i (i)}
							{#if predictLabel(shown, [d.x1, d.x2]) !== d.label}
								<circle class="wrong" cx={x(d.x1)} cy={yS(d.x2)} r="8.5" />
							{/if}
							<circle
								class="pt"
								cx={x(d.x1)}
								cy={yS(d.x2)}
								r="4.5"
								fill={d.label === 1 ? 'var(--series-2)' : 'var(--series-1)'}
							/>
						{/each}
						{#if mode === 'manual'}
							{#if arrow}
								<path class="arrow" d={arrowPath(arrow, x, yS)} />
							{/if}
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
			</div>

			<div class="readout">
				<Scoreboard
					metric={L.logLoss}
					yoursLabel={showingModel ? t(lang, 'fit.current') : undefined}
					yoursColor={showingModel ? 'var(--series-2)' : undefined}
					yours={shownLoss}
					best={bestLoss}
					format={fmtLoss}
				/>
				<Scoreboard
					metric={L.acc}
					yoursLabel={showingModel ? t(lang, 'fit.current') : undefined}
					yoursColor={showingModel ? 'var(--series-2)' : undefined}
					yours={shownAcc}
					best={bestAcc}
					format={fmtAcc}
					higherIsBetter
				/>
				<p class="eq tabular">
					{fill(L.equation, {
						b: fmt(lang, shown.intercept, 2),
						w1: sign(shown.weights[0]),
						w2: sign(shown.weights[1])
					})}
				</p>
				<p class="note">{fill(L.wrong, { n: wrongCount, total: data.length })}</p>
				<p class="note">{L.shading}</p>
				{#if mode === 'model' && path.length}
					<Chart
						label={L.lossChart}
						height={150}
						margin={{ top: 8, right: 8, bottom: 30, left: 52 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const top = Math.min(Math.max(...losses), bestLoss * 4)}
							{@const sx = scaleLinear()
								.domain([0, path.length - 1])
								.range([0, innerWidth])}
							{@const sy = scaleLinear()
								.domain([bestLoss * 0.9, top])
								.range([innerHeight, 0])
								.clamp(true)}
							<AxisY scale={sy} {innerWidth} ticks={3} format={fmtLoss} />
							<AxisX scale={sx} {innerHeight} ticks={4} label={L.stepAxis} />
							<Line
								points={losses.slice(0, stepper.index + 1).map((v, i) => ({ x: i, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
							/>
						{/snippet}
					</Chart>
					<p class="note">{L.loss}</p>
				{/if}
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={example === 'three'
		? threeCode
		: python({
				leaves: data,
				w1: yours.weights[0],
				w2: yours.weights[1],
				intercept: yours.intercept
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
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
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
	.wrong {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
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
