<script lang="ts">
	import { scaleLinear } from 'd3';
	import { untrack } from 'svelte';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitSvm, svmDecision, type SvmModel } from '#lib/ml/svm.ts';
	import { accuracy } from '#lib/ml/metrics.ts';
	import { CRESCENT_BOUNDS, crescentsTest, crescentsTrain } from '#lib/data/crescents.ts';
	import { contourPaths, sampleGrid } from '#lib/viz/grid.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonKernel } from './python.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	/** log10 ranges of the sliders; the sweep runs over the whole γ range in 25 steps. */
	const LOGG_RANGE = [-2, 2] as const;
	const LOGC_RANGE = [-1, 2] as const;
	const START_LOGG = -1;
	const START_LOGC = 0;
	const SWEEP_LOGG = Array.from({ length: 25 }, (_, i) => LOGG_RANGE[0] + i / 6);
	const GRID_CELLS = 60;
	const [XD, YD] = CRESCENT_BOUNDS;

	const Xtr = crescentsTrain.map((p) => [p.x1, p.x2]);
	const ytr = crescentsTrain.map((p) => p.label);
	const Xte = crescentsTest.map((p) => [p.x1, p.x2]);
	const yte = crescentsTest.map((p) => p.label);

	const text = {
		en: {
			gamma: 'γ (how far one point’s influence reaches)',
			c: 'C (penalty per violation)',
			testPts: 'Test points',
			hide: 'hide',
			show: 'show',
			xAxis: 'x₁',
			yAxis: 'x₂',
			chart:
				'Scatter plot of 80 training points of two interleaving half moons, shaded by the class the RBF support vector machine predicts, with its boundary, the dashed margin lines and the support vectors circled.',
			legA: 'upper moon',
			legB: 'lower moon (squares)',
			legTest: 'test points (small, hollow)',
			legMargin: 'margin lines f = ±1',
			testAcc: 'Test accuracy (100 new points)',
			bestHere: 'Best γ at this C',
			stepLabel: 'γ = {g}',
			trainLine: 'Training accuracy: {v}',
			testLine: 'Test accuracy: {v}',
			svLine: 'Support vectors (circled): {n} of 80',
			now: 'γ = {g}, C = {c}',
			algoNote:
				'The algorithm fits one SVM per γ, from 0.01 to 100, at your C. Change C in the You mode.',
			peek: 'The best γ here was chosen by looking at the test points. That is fine for exploring, but its score is too optimistic: an honest choice uses cross-validation on the training points only.',
			curveTitle: 'Accuracy over γ (training dashed, test solid; green: your γ)',
			curveChart:
				'Line chart of the training and test accuracy of the RBF support vector machine against γ on a logarithmic axis.',
			svTitle: 'Support vectors over γ',
			svChart: 'Line chart of the number of support vectors against γ on a logarithmic axis.',
			note: 'Each training point spreads a bell-shaped bump of influence; γ sets how narrow the bump is. Circled points are the support vectors, the only ones whose bumps are used.'
		},
		de: {
			gamma: 'γ (wie weit der Einfluss eines Punkts reicht)',
			c: 'C (Strafe pro Verletzung)',
			testPts: 'Testpunkte',
			hide: 'ausblenden',
			show: 'zeigen',
			xAxis: 'x₁',
			yAxis: 'x₂',
			chart:
				'Streudiagramm von 80 Trainingspunkten zweier ineinandergreifender Halbmonde, eingefärbt nach der Klasse, die die RBF-Support-Vector-Machine vorhersagt, mit Grenze, gestrichelten Rand-Linien und eingekreisten Stützvektoren.',
			legA: 'oberer Mond',
			legB: 'unterer Mond (Quadrate)',
			legTest: 'Testpunkte (klein, hohl)',
			legMargin: 'Rand-Linien f = ±1',
			testAcc: 'Test-Accuracy (100 neue Punkte)',
			bestHere: 'Bestes γ bei diesem C',
			stepLabel: 'γ = {g}',
			trainLine: 'Trainings-Accuracy: {v}',
			testLine: 'Test-Accuracy: {v}',
			svLine: 'Stützvektoren (eingekreist): {n} von 80',
			now: 'γ = {g}, C = {c}',
			algoNote:
				'Der Algorithmus passt für jedes γ von 0,01 bis 100 eine SVM an, bei deinem C. C änderst du im Modus Du.',
			peek: 'Das beste γ wurde hier mit Blick auf die Testpunkte gewählt. Zum Erkunden ist das in Ordnung, aber sein Score ist zu optimistisch: Eine ehrliche Wahl nutzt Kreuzvalidierung nur auf den Trainingspunkten.',
			curveTitle: 'Accuracy über γ (Training gestrichelt, Test durchgezogen; grün: dein γ)',
			curveChart:
				'Liniendiagramm der Trainings- und Test-Accuracy der RBF-Support-Vector-Machine gegen γ auf einer logarithmischen Achse.',
			svTitle: 'Stützvektoren über γ',
			svChart:
				'Liniendiagramm der Anzahl der Stützvektoren gegen γ auf einer logarithmischen Achse.',
			note: 'Jeder Trainingspunkt verteilt eine glockenförmige Beule an Einfluss; γ legt fest, wie schmal sie ist. Eingekreiste Punkte sind die Stützvektoren, nur ihre Beulen werden genutzt.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const uid = $props.id();

	let mode = $state<'manual' | 'model'>('manual');
	let logG = $state(START_LOGG);
	let logC = $state(START_LOGC);
	let testPoints = $state<'off' | 'on'>('off');
	const stepper = new Stepper({ interval: 350 });

	interface Fit {
		model: SvmModel;
		train: number;
		test: number;
	}
	const predict = (m: SvmModel, X: number[][]) => X.map((r) => (svmDecision(m, r) > 0 ? 1 : 0));
	/** Plain cache, not state: a fit never changes once computed. */
	const cache: Record<string, Fit> = {};
	function fitAt(lg: number, lc: number): Fit {
		const key = `${lg.toFixed(3)}|${lc.toFixed(3)}`;
		let f = cache[key];
		if (!f) {
			const model = fitSvm(Xtr, ytr, { C: 10 ** lc, kernel: { type: 'rbf', gamma: 10 ** lg } });
			f = {
				model,
				train: accuracy(ytr, predict(model, Xtr)),
				test: accuracy(yte, predict(model, Xte))
			};
			cache[key] = f;
		}
		return f;
	}

	const yours = $derived(fitAt(logG, logC));
	const sweep = $derived(SWEEP_LOGG.map((lg) => fitAt(lg, logC)));
	const bestIdx = $derived(sweep.reduce((b, f, i) => (f.test > sweep[b].test ? i : b), 0));
	const step = $derived(Math.min(stepper.index, SWEEP_LOGG.length - 1));
	const showModel = $derived(mode === 'model');
	const shownLogG = $derived(showModel ? SWEEP_LOGG[step] : logG);
	const shown = $derived(showModel ? sweep[step] : yours);
	const supportSet = $derived(new Set(shown.model.supportIndices));

	$effect(() => {
		untrack(() => stepper.load(SWEEP_LOGG.length, { play: false }));
		return () => stepper.pause();
	});

	$effect(() => {
		code = pythonKernel({
			train: crescentsTrain,
			test: crescentsTest,
			gamma: 10 ** logG,
			C: 10 ** logC,
			gammas: SWEEP_LOGG.map((lg) => 10 ** lg)
		});
	});

	function reset() {
		stepper.pause();
		logG = START_LOGG;
		logC = START_LOGC;
		stepper.load(SWEEP_LOGG.length, { play: false });
	}

	const proba = $derived.by(() => {
		const m = shown.model;
		return (x: number, y: number) => {
			const p = 1 / (1 + Math.exp(-2 * svmDecision(m, [x, y])));
			return [1 - p, p];
		};
	});

	/** The margin lines f = −1 and f = +1, traced on a grid of decision values. */
	function marginPaths(m: SvmModel, w: number, h: number): string[] {
		const nx = GRID_CELLS;
		const ny = Math.max(2, Math.round((nx * h) / Math.max(1, w)));
		const values = sampleGrid((x, y) => svmDecision(m, [x, y]), XD, YD, nx, ny);
		return contourPaths(values, nx, ny, [-1, 1], w, h);
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 420)));

	const fmtG = (v: number) =>
		v >= 10 ? fmt(lang, v, 0) : v >= 1 ? fmt(lang, v, 1) : fmt(lang, v, v >= 0.1 ? 2 : 3);
	const fmtAcc = (v: number) => `${fmt(lang, v * 100, 0)} %`;
	const logTick = (v: number) => fmtG(10 ** v);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const testOptions = $derived([
		{ value: 'off' as const, label: L.hide },
		{ value: 'on' as const, label: L.show }
	]);
	const legendItems = $derived([
		{ label: L.legA, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legB, color: 'var(--series-2)', kind: 'dot' as const },
		...(testPoints === 'on'
			? [{ label: L.legTest, color: 'var(--ink-2)', kind: 'ring' as const }]
			: []),
		{ label: L.legMargin, color: 'var(--ink)', dashed: true }
	]);

	const sweepX = scaleLinear().domain(LOGG_RANGE);
	const maxSv = $derived(Math.max(...sweep.map((f) => f.model.supportIndices.length)));
</script>

{#snippet sweepChart(
	label: string,
	series: { values: number[]; dashed?: boolean }[],
	domain: [number, number],
	title: string,
	fmtY: (v: number) => string
)}
	<Chart {label} height={140} margin={{ top: 8, right: 10, bottom: 30, left: 42 }}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const sx = sweepX.copy().range([0, innerWidth])}
			{@const sy = scaleLinear().domain(domain).range([innerHeight, 0])}
			<AxisY scale={sy} {innerWidth} ticks={3} format={fmtY} />
			<AxisX scale={sx} {innerHeight} tickValues={[-2, -1, 0, 1, 2]} format={logTick} label="γ" />
			<RuleX value={logG} xScale={sx} {innerHeight} color="var(--series-3)" />
			{#each series as s, k (k)}
				<Line
					points={s.values.map((v, i) => ({ x: SWEEP_LOGG[i], y: v }))}
					xScale={sx}
					yScale={sy}
					color="var(--series-2)"
					dashed={s.dashed}
				/>
				{#if showModel}
					<circle
						cx={sx(SWEEP_LOGG[step])}
						cy={sy(s.values[step])}
						r="4.5"
						fill="var(--series-2)"
						stroke="var(--surface)"
					/>
				{/if}
			{/each}
		{/snippet}
	</Chart>
	<p class="note">{title}</p>
{/snippet}

<div class="top">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>
	<div class="field">
		<span class="label">{L.testPts}</span>
		<SegmentedControl label={L.testPts} options={testOptions} bind:value={testPoints} />
	</div>
</div>

{#if mode === 'manual'}
	<div class="controls">
		<Slider
			label={L.gamma}
			bind:value={logG}
			min={LOGG_RANGE[0]}
			max={LOGG_RANGE[1]}
			step={0.05}
			format={(v) => fmtG(10 ** v)}
		/>
		<Slider
			label={L.c}
			bind:value={logC}
			min={LOGC_RANGE[0]}
			max={LOGC_RANGE[1]}
			step={0.05}
			format={(v) => fmtG(10 ** v)}
		/>
	</div>
{:else}
	<PlayControls {stepper} />
	<p class="note">{L.algoNote}</p>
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
				{@const inset = Math.max(1, innerWidth / GRID_CELLS)}
				<DecisionRegion
					probabilities={proba}
					xScale={x}
					yScale={yS}
					{innerWidth}
					{innerHeight}
					cells={GRID_CELLS}
				/>
				<clipPath id="kernel-clip-{uid}">
					<rect
						x={inset}
						y={inset}
						width={Math.max(0, innerWidth - 2 * inset)}
						height={Math.max(0, innerHeight - 2 * inset)}
					/>
				</clipPath>
				<g clip-path="url(#kernel-clip-{uid})" aria-hidden="true">
					{#each marginPaths(shown.model, innerWidth, innerHeight) as d, i (i)}
						<path class="margin" {d} />
					{/each}
				</g>
				<AxisY scale={yS} {innerWidth} label={L.yAxis} ticks={5} />
				<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} />
				{#each crescentsTrain as p, i (i)}
					{#if supportSet.has(i)}
						<circle class="sv" cx={x(p.x1)} cy={yS(p.x2)} r="8.5" />
					{/if}
					{#if p.label === 0}
						<circle class="pt" cx={x(p.x1)} cy={yS(p.x2)} r="4.5" fill="var(--series-1)" />
					{:else}
						<rect
							class="pt"
							x={x(p.x1) - 4}
							y={yS(p.x2) - 4}
							width="8"
							height="8"
							fill="var(--series-2)"
						/>
					{/if}
				{/each}
				{#if testPoints === 'on'}
					{#each crescentsTest as p, i (i)}
						{#if p.label === 0}
							<circle class="test" cx={x(p.x1)} cy={yS(p.x2)} r="3" stroke="var(--series-1)" />
						{:else}
							<rect
								class="test"
								x={x(p.x1) - 3}
								y={yS(p.x2) - 3}
								width="6"
								height="6"
								stroke="var(--series-2)"
							/>
						{/if}
					{/each}
				{/if}
			{/snippet}
		</Chart>
		<Legend items={legendItems} />
		<p class="note">{L.note}</p>
	</div>

	<div class="readout">
		<Scoreboard
			metric={L.testAcc}
			yours={yours.test}
			best={showModel ? shown.test : sweep[bestIdx].test}
			bestLabel={showModel ? fill(L.stepLabel, { g: fmtG(10 ** shownLogG) }) : L.bestHere}
			format={fmtAcc}
			higherIsBetter
			tolerance={0.001}
		/>
		{#if !showModel}<p class="note">{L.peek}</p>{/if}
		<p class="eq tabular">{fill(L.now, { g: fmtG(10 ** shownLogG), c: fmtG(10 ** logC) })}</p>
		<p class="note">{fill(L.trainLine, { v: fmtAcc(shown.train) })}</p>
		<p class="note">{fill(L.testLine, { v: fmtAcc(shown.test) })}</p>
		<p class="note">{fill(L.svLine, { n: supportSet.size })}</p>
		{@render sweepChart(
			L.curveChart,
			[{ values: sweep.map((f) => f.train), dashed: true }, { values: sweep.map((f) => f.test) }],
			[0.6, 1],
			L.curveTitle,
			fmtAcc
		)}
		{#if showModel}
			{@render sweepChart(
				L.svChart,
				[{ values: sweep.map((f) => f.model.supportIndices.length) }],
				[0, Math.max(10, Math.ceil(maxSv / 10) * 10)],
				L.svTitle,
				(v) => fmt(lang, v, 0)
			)}
		{/if}
	</div>
</div>

<style>
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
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
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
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
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.test {
		fill: none;
		stroke-width: 1.4;
	}
	.sv {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.margin {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.3;
		stroke-dasharray: 5 4;
		stroke-opacity: 0.75;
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
