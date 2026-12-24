<script lang="ts">
	import { scaleLinear, scaleSymlog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		CHARGE_DOMAIN,
		CHARGE_TIME_DOMAIN,
		CONSUMPTION_DOMAIN,
		FAST_CHARGE_NOISE_SD,
		FUEL_NOISE_SD,
		SPEED_DOMAIN,
		fastChargeSample,
		fastChargeTruth,
		fuelSample,
		fuelTruth,
		minutesToU,
		speedToU
	} from '#lib/data/synthetic.ts';
	import { fitPoly, msePoly, predictPoly } from '#lib/ml/poly.ts';
	import { biasVariance, expectedTestMse, meanOf } from '#lib/ml/evaluation.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const R = 20;
	const N_TRAIN = 15;
	// Degrees 8 and 9 on 15 cars explode at the edges (variance in the thousands) and drown the chart
	const MAX_DEGREE = 7;
	const SEEDS = Array.from({ length: R }, (_, i) => i + 1);
	const DEGREES = Array.from({ length: MAX_DEGREE + 1 }, (_, i) => i);
	type Example = 'fuel' | 'charge';
	/** Everything that differs between the two examples: the world the training sets come from. */
	interface World {
		truth: (x: number) => number;
		noiseSd: number;
		xDomain: [number, number];
		yDomain: [number, number];
		toU: (x: number) => number;
		sample: (seed: number, n: number) => { x: number; y: number }[];
		/** Top of the learning-curve axis. */
		learnMax: number;
	}
	const WORLDS: Record<Example, World> = {
		fuel: {
			truth: fuelTruth,
			noiseSd: FUEL_NOISE_SD,
			xDomain: SPEED_DOMAIN,
			yDomain: CONSUMPTION_DOMAIN,
			toU: speedToU,
			sample: (seed, n) => fuelSample(seed, n).map((p) => ({ x: p.speed, y: p.consumption })),
			learnMax: 3
		},
		charge: {
			truth: fastChargeTruth,
			noiseSd: FAST_CHARGE_NOISE_SD,
			xDomain: CHARGE_TIME_DOMAIN,
			yDomain: CHARGE_DOMAIN,
			toU: minutesToU,
			sample: (seed, n) => fastChargeSample(seed, n).map((p) => ({ x: p.minutes, y: p.charge })),
			learnMax: 60
		}
	};
	const SIZES = Array.from({ length: 26 }, (_, i) => i + 5);
	const DEFAULT_DEGREE = 1;
	const clipId = 'bv-clip';

	const text = {
		en: {
			exFuel: 'Fuel (parabola)',
			exCharge: 'Fast charging (corner)',
			scenarioFuel: 'Training sets of 15 cars; the true curve is a parabola.',
			scenarioCharge:
				'Training sets of 15 charge readings; the true curve runs straight to 80 % and then bends away at a corner.',
			xAxisCharge: 'Minutes on the charger',
			yAxisCharge: 'Battery charge (%)',
			chartCharge:
				'Chart of minutes on the charger against battery charge: the true curve, the fitted curves of the training sets drawn so far, their average and the points of the latest training set.',
			degNoteCharge:
				'Vertical axis compressed (symlog). Bias² falls fast up to degree 3 and then stays clearly above zero: no polynomial has a corner. Part of what remains at high degrees is the unsteady average of 20 wild curves.',
			learnNoteCharge:
				'Average over the same 20 training-set seeds for every n; sizes below degree + 2 and degenerate fits are skipped. The vertical axis is cut at 60.',
			degree: 'Degree of the polynomial',
			bestLabel: 'Best degree ({d})',
			view: 'View',
			resampling: 'Resampling',
			learning: 'Learning curve',
			newSet: 'New training set',
			showAll: 'Show all 20',
			again: 'Start over',
			counter: 'Training sets drawn: {k} of 20',
			xAxis: 'Speed (km/h)',
			yAxis: 'Consumption (l/100 km)',
			chart:
				'Chart of speed against fuel consumption: the true curve, the fitted curves of the training sets drawn so far, their average and the points of the latest training set.',
			legTruth: 'true curve',
			legFits: 'fitted curves',
			legMean: 'average of the fits',
			legData: 'latest training set',
			bias2: 'bias²',
			variance: 'variance',
			noise: 'noise',
			total: 'expected error',
			decomp: 'Expected error on new data, split up',
			decompBar: 'Stacked bar: bias², variance and noise add up to the expected error.',
			degChart:
				'Line chart over the polynomial degree of bias², variance and expected error, on a compressed vertical axis.',
			degAxis: 'degree',
			degNote:
				'Vertical axis compressed (symlog). Bias² is near zero at degree 2, the truth is a parabola. At high degrees even the average of 20 wild curves is a little unsteady, so bias² wobbles too.',
			bestNote: 'Lowest expected error: degree {d} ({v}).',
			stepLabel: 'Degree {d}',
			stepBest: 'Best degree: {d}',
			run: 'Sweep the degrees',
			restart: 'Sweep again',
			learnChart:
				'Line chart of training-set size against the average training error and the average true error of your degree.',
			learnX: 'Training set size n',
			learnY: 'Squared error',
			legTrain: 'training error',
			legTrue: 'error on new data',
			legNoise: 'noise level',
			learnNote:
				'Average over the same 20 training-set seeds for every n; sizes below degree + 2 and degenerate fits are skipped. The vertical axis is cut at 3.',
			learnAt: 'At n = {n}: training error {a}, error on new data {b}, noise {c}.',
			clipNote: 'Curves are clipped to the plot; high degrees leave it at the edges.'
		},
		de: {
			exFuel: 'Verbrauch (Parabel)',
			exCharge: 'Schnellladen (Knick)',
			scenarioFuel: 'Trainingssets aus 15 Autos; die wahre Kurve ist eine Parabel.',
			scenarioCharge:
				'Trainingssets aus 15 Ladeständen; die wahre Kurve steigt gerade bis 80 % und knickt dann ab.',
			xAxisCharge: 'Minuten am Ladegerät',
			yAxisCharge: 'Akkustand (%)',
			chartCharge:
				'Diagramm von Minuten am Ladegerät gegen Akkustand: die wahre Kurve, die angepassten Kurven der bisher gezogenen Trainingssets, ihr Durchschnitt und die Punkte des letzten Trainingssets.',
			degNoteCharge:
				'Senkrechte Achse gestaucht (Symlog). Der Bias² fällt bis Grad 3 schnell und bleibt dann deutlich über null: Kein Polynom hat einen Knick. Ein Teil des Rests bei hohen Graden ist der unruhige Durchschnitt von 20 wilden Kurven.',
			learnNoteCharge:
				'Mittel über dieselben 20 Seeds für jedes n; Größen unter Grad + 2 und entartete Anpassungen fehlen. Die senkrechte Achse ist bei 60 abgeschnitten.',
			degree: 'Grad des Polynoms',
			bestLabel: 'Bester Grad ({d})',
			view: 'Ansicht',
			resampling: 'Neu ziehen',
			learning: 'Lernkurve',
			newSet: 'Neues Trainingsset',
			showAll: 'Alle 20 zeigen',
			again: 'Von vorn',
			counter: 'Gezogene Trainingssets: {k} von 20',
			xAxis: 'Tempo (km/h)',
			yAxis: 'Verbrauch (l/100 km)',
			chart:
				'Diagramm von Tempo gegen Spritverbrauch: die wahre Kurve, die angepassten Kurven der bisher gezogenen Trainingssets, ihr Durchschnitt und die Punkte des letzten Trainingssets.',
			legTruth: 'wahre Kurve',
			legFits: 'angepasste Kurven',
			legMean: 'Durchschnitt der Anpassungen',
			legData: 'letztes Trainingsset',
			bias2: 'Bias²',
			variance: 'Varianz',
			noise: 'Rauschen',
			total: 'erwarteter Fehler',
			decomp: 'Erwarteter Fehler bei neuen Daten, aufgeteilt',
			decompBar: 'Gestapelter Balken: Bias², Varianz und Rauschen ergeben den erwarteten Fehler.',
			degChart:
				'Liniendiagramm über den Polynomgrad von Bias², Varianz und erwartetem Fehler auf einer gestauchten senkrechten Achse.',
			degAxis: 'Grad',
			degNote:
				'Senkrechte Achse gestaucht (Symlog). Bei Grad 2 ist der Bias² fast null, die Wahrheit ist eine Parabel. Bei hohen Graden ist selbst der Durchschnitt von 20 wilden Kurven etwas unruhig, deshalb schwankt auch der Bias².',
			bestNote: 'Kleinster erwarteter Fehler: Grad {d} ({v}).',
			stepLabel: 'Grad {d}',
			stepBest: 'Bester Grad: {d}',
			run: 'Grade durchlaufen',
			restart: 'Noch einmal durchlaufen',
			learnChart:
				'Liniendiagramm der Größe des Trainingssets gegen den mittleren Trainingsfehler und den mittleren wahren Fehler deines Grads.',
			learnX: 'Größe n des Trainingssets',
			learnY: 'Quadratischer Fehler',
			legTrain: 'Trainingsfehler',
			legTrue: 'Fehler auf neuen Daten',
			legNoise: 'Rauschniveau',
			learnNote:
				'Mittel über dieselben 20 Seeds für jedes n; Größen unter Grad + 2 und entartete Anpassungen fehlen. Die senkrechte Achse ist bei 3 abgeschnitten.',
			learnAt: 'Bei n = {n}: Trainingsfehler {a}, Fehler auf neuen Daten {b}, Rauschen {c}.',
			clipNote:
				'Kurven werden am Rand des Diagramms abgeschnitten; hohe Grade verlassen es an den Enden.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	// --- The twenty training sets and every fit, computed once per example -------------------
	function prepare(w: World) {
		const [x0, x1] = w.xDomain;
		const grid = Array.from({ length: 41 }, (_, i) => x0 + (i * (x1 - x0)) / 40);
		const truth = grid.map(w.truth);
		const noiseVar = w.noiseSd ** 2;
		const sets = SEEDS.map((seed) => w.sample(seed, N_TRAIN));
		const gridU = grid.map(w.toU);
		const preds = DEGREES.map((d) =>
			sets.map((set) => {
				const m = fitPoly(
					set.map((p) => w.toU(p.x)),
					set.map((p) => p.y),
					d
				);
				return gridU.map((u) => predictPoly(m, u));
			})
		);
		const stats = preds.map((p) => biasVariance(p, truth, noiseVar));
		const best = stats.reduce((b, s, d) => (s.total < stats[b].total ? d : b), 0);
		return { w, grid, truth, noiseVar, sets, preds, stats, best };
	}
	const prepared: Partial<Record<Example, ReturnType<typeof prepare>>> = {};
	const prep = (e: Example) => (prepared[e] ??= prepare(WORLDS[e]));

	let example = $state<Example>('fuel');
	const P = $derived(prep(example));
	const W = $derived(P.w);
	const GRID = $derived(P.grid);
	const TRUTH = $derived(P.truth);
	const NOISE_VAR = $derived(P.noiseVar);
	const sets = $derived(P.sets);
	const preds = $derived(P.preds);
	const stats = $derived(P.stats);
	const best = $derived(P.best);
	const exampleOptions = $derived([
		{ value: 'fuel' as const, label: L.exFuel },
		{ value: 'charge' as const, label: L.exCharge }
	]);
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
		mode = 'manual';
		view = 'resampling';
	}

	let mode = $state<'manual' | 'model'>('manual');
	let view = $state<'resampling' | 'learning'>('resampling');
	let degree = $state(DEFAULT_DEGREE);
	let revealed = $state(1);
	let path = $state<number[]>([]);
	const stepper = new Stepper({ interval: 600 });

	$effect(() => {
		void degree;
		revealed = 1;
	});
	$effect(() => () => stepper.pause());

	const sweeping = $derived(mode === 'model' && path.length > 0);
	const activeDeg = $derived(sweeping ? path[stepper.index] : degree);
	const activeShown = $derived(sweeping ? R : revealed);
	const effView = $derived(mode === 'manual' ? view : 'resampling');
	const st = $derived(stats[activeDeg]);

	const shownPreds = $derived(preds[activeDeg].slice(0, activeShown));
	const meanCurve = $derived(GRID.map((_, g) => meanOf(shownPreds.map((p) => p[g]))));
	const toPts = (ys: number[]) => GRID.map((x, i) => ({ x, y: ys[i] }));
	const latest = $derived(sets[activeShown - 1]);

	function runSweep() {
		path = [...DEGREES, best];
		stepper.load(path.length);
	}
	function reset() {
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
		degree = DEFAULT_DEGREE;
		revealed = 1;
	}

	// --- Learning curve for the chosen degree ------------------------------------------------
	const learning = $derived.by(() => {
		const d = degree;
		const w = W;
		const rows: { n: number; train: number; truth: number }[] = [];
		for (const n of SIZES.filter((n) => n >= d + 2)) {
			const train: number[] = [];
			const truth: number[] = [];
			for (const seed of SEEDS) {
				const s = w.sample(seed, n);
				const u = s.map((p) => w.toU(p.x));
				const y = s.map((p) => p.y);
				let m;
				try {
					m = fitPoly(u, y, d);
				} catch {
					continue; // too few distinct speeds for this degree: the fit is degenerate
				}
				train.push(msePoly(m, u, y));
				truth.push(
					expectedTestMse((x) => predictPoly(m, w.toU(x)), w.truth, w.noiseSd, w.xDomain, 300)
				);
			}
			if (train.length >= R / 2) rows.push({ n, train: meanOf(train), truth: meanOf(truth) });
		}
		return rows;
	});
	const learnAt = $derived(learning.find((r) => r.n === N_TRAIN) ?? learning[learning.length - 1]);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 420)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const viewOptions = $derived([
		{ value: 'resampling' as const, label: L.resampling },
		{ value: 'learning' as const, label: L.learning }
	]);
	const fmtV = (v: number) =>
		v >= 100 ? fmt(lang, v, 0) : v >= 10 ? fmt(lang, v, 1) : fmt(lang, v, 2);
	const COLORS = {
		bias: 'var(--series-4)',
		variance: 'var(--series-7)',
		noise: 'var(--series-5)',
		total: 'var(--ink)'
	};
	const parts = $derived([
		{ key: 'bias2', label: L.bias2, v: st.bias2, color: COLORS.bias },
		{ key: 'variance', label: L.variance, v: st.variance, color: COLORS.variance },
		{ key: 'noise', label: L.noise, v: st.noise, color: COLORS.noise }
	]);
	const mainLegend = $derived([
		{ label: L.legTruth, color: 'var(--ink)', dashed: true },
		{ label: L.legFits, color: 'var(--series-2)' },
		{ label: L.legMean, color: 'var(--series-3)' },
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const }
	]);
	const decompLegend = $derived([
		{ label: L.bias2, color: COLORS.bias },
		{ label: L.variance, color: COLORS.variance },
		{ label: L.total, color: COLORS.total },
		{ label: L.noise, color: COLORS.noise, dashed: true }
	]);
	const learnLegend = $derived([
		{ label: L.legTrain, color: 'var(--series-1)' },
		{ label: L.legTrue, color: 'var(--series-2)' },
		{ label: L.legNoise, color: 'var(--ink-2)', dashed: true }
	]);
	const upTo = $derived(sweeping ? Math.min(stepper.index, MAX_DEGREE) : MAX_DEGREE);
	const stepText = $derived(
		sweeping
			? stepper.index === path.length - 1
				? fill(L.stepBest, { d: best })
				: fill(L.stepLabel, { d: activeDeg })
			: ''
	);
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
		<p class="note scenario">{example === 'charge' ? L.scenarioCharge : L.scenarioFuel}</p>
	</div>
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.degree}
				bind:value={degree}
				min={0}
				max={MAX_DEGREE}
				step={1}
				format={(v) => String(v)}
			/>
			<div class="field">
				<span class="label">{L.view}</span>
				<SegmentedControl label={L.view} options={viewOptions} bind:value={view} />
			</div>
		</div>
		{#if effView === 'resampling'}
			<div class="buttons">
				<Button variant="primary" onclick={() => (revealed = Math.min(R, revealed + 1))}
					>{L.newSet}</Button
				>
				<Button onclick={() => (revealed = R)}>{L.showAll}</Button>
				<Button onclick={() => (revealed = 1)}>{L.again}</Button>
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		{/if}
	{:else}
		<div class="buttons">
			<Button variant="primary" onclick={runSweep}>{path.length ? L.restart : L.run}</Button>
		</div>
		{#if path.length}
			<PlayControls {stepper} />
			<p class="note strong" aria-live="polite">{stepText}</p>
		{/if}
	{/if}
	{#if (mode === 'manual' && effView !== 'resampling') || (mode === 'model' && path.length)}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			{#if effView === 'resampling'}
				<Chart label={example === 'charge' ? L.chartCharge : L.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(W.xDomain).range([0, innerWidth])}
						{@const y = scaleLinear().domain(W.yDomain).range([innerHeight, 0])}
						<AxisY
							scale={y}
							{innerWidth}
							label={example === 'charge' ? L.yAxisCharge : L.yAxis}
							grid
						/>
						<AxisX
							scale={x}
							{innerHeight}
							label={example === 'charge' ? L.xAxisCharge : L.xAxis}
							ticks={6}
						/>
						<clipPath id={clipId}><rect width={innerWidth} height={innerHeight} /></clipPath>
						<g clip-path="url(#{clipId})">
							<g opacity="0.3">
								{#each shownPreds as p, i (i)}
									{#if i !== activeShown - 1}
										<Line
											points={toPts(p)}
											xScale={x}
											yScale={y}
											color="var(--series-2)"
											width={1.5}
										/>
									{/if}
								{/each}
							</g>
							<Line
								points={toPts(shownPreds[activeShown - 1])}
								xScale={x}
								yScale={y}
								color="var(--series-2)"
								width={2}
							/>
							<Line
								points={toPts(TRUTH)}
								xScale={x}
								yScale={y}
								color="var(--ink)"
								dashed
								width={2}
							/>
							<Line
								points={toPts(meanCurve)}
								xScale={x}
								yScale={y}
								color="var(--series-3)"
								width={3.5}
							/>
						</g>
						{#each latest as d, i (i)}
							<circle class="pt" cx={x(d.x)} cy={y(d.y)} r="4.5" />
						{/each}
					{/snippet}
				</Chart>
				<p class="hint">
					{fill(L.counter, { k: activeShown })} · {L.clipNote}
				</p>
				<Legend items={mainLegend} />
			{:else}
				<Chart label={L.learnChart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear()
							.domain([SIZES[0], SIZES[SIZES.length - 1]])
							.range([0, innerWidth])}
						{@const y = scaleLinear().domain([0, W.learnMax]).range([innerHeight, 0])}
						<AxisY
							scale={y}
							{innerWidth}
							label={L.learnY}
							grid
							format={(v) => fmt(lang, v, W.learnMax < 10 ? 1 : 0)}
						/>
						<AxisX scale={x} {innerHeight} label={L.learnX} ticks={6} />
						<clipPath id={clipId}><rect width={innerWidth} height={innerHeight} /></clipPath>
						<g clip-path="url(#{clipId})">
							<RuleY value={NOISE_VAR} yScale={y} {innerWidth} color="var(--ink-2)" />
							<Line
								points={learning.map((r) => ({ x: r.n, y: r.truth }))}
								xScale={x}
								yScale={y}
								color="var(--series-2)"
								width={2.5}
							/>
							<Line
								points={learning.map((r) => ({ x: r.n, y: r.train }))}
								xScale={x}
								yScale={y}
								color="var(--series-1)"
								width={2.5}
							/>
						</g>
					{/snippet}
				</Chart>
				<p class="hint">{example === 'charge' ? L.learnNoteCharge : L.learnNote}</p>
				<Legend items={learnLegend} />
			{/if}
		</div>

		<div class="readout">
			{#if effView === 'resampling'}
				<Scoreboard
					metric={L.total}
					yoursLabel={sweeping ? t(lang, 'fit.current') : undefined}
					yoursColor={sweeping ? 'var(--series-2)' : undefined}
					yours={st.total}
					best={stats[best].total}
					bestLabel={fill(L.bestLabel, { d: best })}
					format={fmtV}
				/>
				<p class="note strong">{L.decomp}</p>
				<div class="stack" role="img" aria-label={L.decompBar}>
					{#each parts as p (p.key)}
						<span style:width="{(p.v / st.total) * 100}%" style:background={p.color}></span>
					{/each}
				</div>
				<ul class="parts tabular">
					{#each parts as p (p.key)}
						<li>
							<span class="sw" style:background={p.color}></span>
							<span>{p.label}</span>
							<b>{fmtV(p.v)}</b>
						</li>
					{/each}
					<li class="sum">
						<span class="sw" style:background={COLORS.total}></span>
						<span>{L.total}</span>
						<b>{fmtV(st.total)}</b>
					</li>
				</ul>
				<Chart label={L.degChart} height={210} margin={{ top: 8, right: 10, bottom: 30, left: 44 }}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const hi = Math.max(...stats.map((s) => s.total))}
						{@const sx = scaleLinear().domain([0, MAX_DEGREE]).range([0, innerWidth])}
						{@const sy = scaleSymlog().constant(0.1).domain([0, hi]).range([innerHeight, 0]).nice()}
						<AxisY
							scale={sy}
							{innerWidth}
							tickValues={[0, 1, 10, 100, 1000].filter((v) => v <= sy.domain()[1])}
							format={(v) => fmt(lang, v, v < 1 && v > 0 ? 1 : 0)}
						/>
						<AxisX
							scale={sx}
							{innerHeight}
							tickValues={DEGREES}
							label={L.degAxis}
							format={(v) => String(v)}
						/>
						<RuleY value={NOISE_VAR} yScale={sy} {innerWidth} color={COLORS.noise} />
						<Line
							points={DEGREES.slice(0, upTo + 1).map((d) => ({ x: d, y: stats[d].total }))}
							xScale={sx}
							yScale={sy}
							color={COLORS.total}
							width={2.5}
						/>
						<Line
							points={DEGREES.slice(0, upTo + 1).map((d) => ({ x: d, y: stats[d].bias2 }))}
							xScale={sx}
							yScale={sy}
							color={COLORS.bias}
							width={2}
						/>
						<Line
							points={DEGREES.slice(0, upTo + 1).map((d) => ({ x: d, y: stats[d].variance }))}
							xScale={sx}
							yScale={sy}
							color={COLORS.variance}
							width={2}
						/>
						<circle class="cur" cx={sx(activeDeg)} cy={sy(stats[activeDeg].total)} r="5.5" />
					{/snippet}
				</Chart>
				<Legend items={decompLegend} />
				<p class="note">{example === 'charge' ? L.degNoteCharge : L.degNote}</p>
				<p class="note">{fill(L.bestNote, { d: best, v: fmtV(stats[best].total) })}</p>
			{:else}
				<Scoreboard
					metric={L.learnY}
					yours={learnAt.truth}
					best={NOISE_VAR}
					bestLabel={L.legNoise}
					matchedText=""
					format={fmtV}
				/>
				<p class="note">
					{fill(L.learnAt, {
						n: learnAt.n,
						a: fmtV(learnAt.train),
						b: fmtV(learnAt.truth),
						c: fmtV(NOISE_VAR)
					})}
				</p>
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={python({
		example,
		sets: sets.map((s) => ({ x: s.map((p) => p.x), y: s.map((p) => p.y) })),
		shown: activeShown,
		degree: activeDeg,
		noiseSd: W.noiseSd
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
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(240px, 1fr);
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
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.cur {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
		min-width: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.strong {
		font-weight: 700;
		color: var(--ink);
	}
	.stack {
		display: flex;
		height: 14px;
		border-radius: 4px;
		overflow: hidden;
		background: var(--grid);
	}
	.stack span {
		display: block;
		height: 100%;
	}
	.parts {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		gap: 0.2rem;
		font-size: 0.9rem;
	}
	.parts li {
		display: grid;
		grid-template-columns: auto 1fr auto;
		gap: 0.5rem;
		align-items: center;
	}
	.parts .sum {
		border-top: 1px solid var(--grid);
		padding-top: 0.2rem;
	}
	.sw {
		width: 12px;
		height: 12px;
		border-radius: 3px;
		display: inline-block;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
