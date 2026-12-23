<!--
	Example "Shells": Gaussian naive Bayes on two continuous features. You drag one bell per class
	and feature (centre handle = both means, side handles = 2 standard deviations); the bells
	appear on the margins, their product as upright ellipses in the plot. The algorithm fits the
	bells feature by feature, and its last step shows the tilt that the naive model leaves out.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { untrack } from 'svelte';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		fitGaussianNB,
		fitQDA,
		gaussianNLL,
		gaussianProba,
		normalLogPdf,
		qdaProba,
		type GaussianNB
	} from '#lib/ml/naiveBayes.ts';
	import {
		SHELL_CLASSES,
		SHELL_LENGTH_DOMAIN,
		SHELL_WIDTH_DOMAIN,
		shellsTest,
		shellsTrain
	} from '#lib/data/shells.ts';
	import type { LabeledPoint } from '#lib/ml/types.ts';
	import { contourPaths, sampleGrid } from '#lib/viz/grid.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonGaussian } from './python.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	interface Bells {
		/** Per class: mean length, mean width, sd of length, sd of width. */
		mx: number;
		my: number;
		sx: number;
		sy: number;
	}
	const START: Bells[] = [
		{ mx: 30, my: 24, sx: 3, sy: 3 },
		{ mx: 60, my: 38, sx: 4, sy: 4 }
	];
	const MIN_SD = 1;
	const GRID_CELLS = 60;
	const STEPS = 4; // 0 prior, 1 length, 2 width, 3 the tilt
	const XD = SHELL_LENGTH_DOMAIN;
	const YD = SHELL_WIDTH_DOMAIN;
	const COLORS = ['var(--series-1)', 'var(--series-2)'];

	const Xtr = shellsTrain.map((p) => [p.x1, p.x2]);
	const ytr = shellsTrain.map((p) => p.label);
	const fitted = fitGaussianNB(Xtr, ytr);
	const fittedLength = fitGaussianNB(
		shellsTrain.map((p) => [p.x1]),
		ytr
	);
	const qda = fitQDA(Xtr, ytr);
	const fittedNLL = gaussianNLL(fitted, Xtr, ytr);

	const text = {
		en: {
			testPts: 'Test shells',
			hide: 'hide',
			show: 'show',
			xAxis: 'Length (mm)',
			yAxis: 'Width (mm)',
			chart:
				'Scatter plot of 50 shells by length and width, cockles as circles and mussels as squares, shaded by the kind naive Bayes predicts, with one ellipse per kind at one and two standard deviations.',
			topChart:
				'The bell curves of the length for both kinds, above the scatter plot, with a tick for every shell.',
			rightChart:
				'The bell curves of the width for both kinds, to the right of the scatter plot, with a tick for every shell.',
			handleC: '{c}: centre at length {x} mm, width {y} mm',
			handleX: '{c}: length spread, 2 standard deviations = {v} mm',
			handleY: '{c}: width spread, 2 standard deviations = {v} mm',
			legC: 'cockles',
			legM: 'mussels (squares)',
			legTest: 'test shells (small, hollow)',
			legEllipse: 'bells multiplied: 1 and 2 standard deviations',
			legTilt: 'with the tilt (full covariance, QDA): ellipses and boundary',
			hint: 'Drag the big dot of each kind to move its bells, the small dots on the right and on top to make them wider or narrower. The ellipses are where the two bells multiplied are equally high.',
			nll: 'Average surprise per shell (−log density)',
			nllNote:
				'How badly your bells fit the shells of their own kind: −log N(length) − log N(width), averaged. Lower means the bells sit where the shells are.',
			table: 'Bells',
			kind: 'Kind',
			mean: 'mean',
			sd: 'sd',
			lengthCol: 'Length',
			widthCol: 'Width',
			trainAcc: 'Training accuracy: {v}',
			testAcc: 'Test accuracy (40 new shells): {v}',
			qdaAcc: 'With the tilt (full covariance, QDA): {a} training, {b} test',
			step0:
				'Start: before any measurement, only the prior counts. 25 of the 50 training shells are cockles, so each kind gets 50 %.',
			step1:
				'Length only: per kind, the mean and standard deviation of the length give one bell each. The boundary is a vertical cut, and length alone gets {v} of the training shells right.',
			step2:
				'Width too: one bell per kind for the width, computed separately. Naive Bayes multiplies the two bells, so its ellipses stand upright. Now it gets {a} of the training shells and {b} of the test shells right.',
			step3:
				'What the naive assumption leaves out: within each kind, longer shells are also wider (correlation {r0} for cockles, {r1} for mussels). The dashed tilted ellipses are the real shape. Naive Bayes misses small cockles, which are narrow like mussels; a model with the tilt (QDA, dashed boundary) gets all shells right.',
			noFit: '–',
			stepLabel: 'Step {i}'
		},
		de: {
			testPts: 'Test-Muscheln',
			hide: 'ausblenden',
			show: 'zeigen',
			xAxis: 'Länge (mm)',
			yAxis: 'Breite (mm)',
			chart:
				'Streudiagramm von 50 Muscheln nach Länge und Breite, Herzmuscheln als Kreise und Miesmuscheln als Quadrate, eingefärbt nach der Art, die naive Bayes vorhersagt, mit einer Ellipse pro Art bei einer und zwei Standardabweichungen.',
			topChart:
				'Die Glockenkurven der Länge für beide Arten, über dem Streudiagramm, mit einem Strich für jede Muschel.',
			rightChart:
				'Die Glockenkurven der Breite für beide Arten, rechts neben dem Streudiagramm, mit einem Strich für jede Muschel.',
			handleC: '{c}: Mitte bei Länge {x} mm, Breite {y} mm',
			handleX: '{c}: Streuung der Länge, 2 Standardabweichungen = {v} mm',
			handleY: '{c}: Streuung der Breite, 2 Standardabweichungen = {v} mm',
			legC: 'Herzmuscheln',
			legM: 'Miesmuscheln (Quadrate)',
			legTest: 'Test-Muscheln (klein, hohl)',
			legEllipse: 'Glocken multipliziert: 1 und 2 Standardabweichungen',
			legTilt: 'mit Neigung (volle Kovarianz, QDA): Ellipsen und Grenze',
			hint: 'Zieh den großen Punkt jeder Art, um ihre Glocken zu verschieben, und die kleinen Punkte rechts und oben, um sie breiter oder schmaler zu machen. Die Ellipsen liegen dort, wo das Produkt der beiden Glocken gleich hoch ist.',
			nll: 'Mittlere Überraschung pro Muschel (−log Dichte)',
			nllNote:
				'Wie schlecht deine Glocken zu den Muscheln ihrer eigenen Art passen: −log N(Länge) − log N(Breite), gemittelt. Kleiner heißt, die Glocken sitzen dort, wo die Muscheln liegen.',
			table: 'Glocken',
			kind: 'Art',
			mean: 'Mittel',
			sd: 'Std.',
			lengthCol: 'Länge',
			widthCol: 'Breite',
			trainAcc: 'Trainings-Accuracy: {v}',
			testAcc: 'Test-Accuracy (40 neue Muscheln): {v}',
			qdaAcc: 'Mit der Neigung (volle Kovarianz, QDA): {a} Training, {b} Test',
			step0:
				'Start: Ohne Messung zählt nur die A-priori-Wahrscheinlichkeit. 25 der 50 Trainingsmuscheln sind Herzmuscheln, also bekommt jede Art 50 %.',
			step1:
				'Nur die Länge: Mittelwert und Standardabweichung der Länge ergeben je Art eine Glocke. Die Grenze ist ein senkrechter Schnitt, und die Länge allein ordnet {v} der Trainingsmuscheln richtig zu.',
			step2:
				'Dazu die Breite: je Art eine Glocke für die Breite, getrennt berechnet. Naive Bayes multipliziert die beiden Glocken, deshalb stehen seine Ellipsen aufrecht. Jetzt liegt es bei {a} der Trainingsmuscheln und {b} der Testmuscheln richtig.',
			step3:
				'Was die naive Annahme weglässt: Innerhalb jeder Art sind längere Muscheln auch breiter (Korrelation {r0} bei Herzmuscheln, {r1} bei Miesmuscheln). Die gestrichelten, geneigten Ellipsen zeigen die echte Form. Naive Bayes verfehlt kleine Herzmuscheln, die schmal sind wie Miesmuscheln; ein Modell mit Neigung (QDA, gestrichelte Grenze) ordnet alle Muscheln richtig zu.',
			noFit: '–',
			stepLabel: 'Schritt {i}'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const uid = $props.id();
	const kindName = (k: number) => SHELL_CLASSES[k][lang];
	const pct = (v: number) => `${fmt(lang, v * 100, 0)}\u00A0%`;

	let mode = $state<'manual' | 'model'>('manual');
	let testPoints = $state<'off' | 'on'>('off');
	let bells = $state<Bells[]>(START.map((b) => ({ ...b })));
	const stepper = new Stepper({ interval: 1400 });

	$effect(() => {
		untrack(() => stepper.load(STEPS, { play: false }));
		return () => stepper.pause();
	});
	$effect(() => {
		if (mode !== 'model') stepper.pause();
	});

	const toModel = (b: Bells[]): GaussianNB => ({
		classLogPrior: fitted.classLogPrior,
		means: b.map((c) => [c.mx, c.my]),
		variances: b.map((c) => [c.sx ** 2, c.sy ** 2])
	});
	const fromModel = (m: GaussianNB): Bells[] =>
		m.means.map((mu, k) => ({
			mx: mu[0],
			my: mu[1],
			sx: Math.sqrt(m.variances[k][0]),
			sy: Math.sqrt(m.variances[k][1])
		}));
	const fittedBells = fromModel(fitted);

	const yours = $derived(toModel(bells));
	const yourNLL = $derived(gaussianNLL(yours, Xtr, ytr));

	const showModel = $derived(mode === 'model');
	const step = $derived(showModel ? stepper.index : STEPS - 1);
	/** Bells shown on the margins and in the plot: yours, or the algorithm's at its step. */
	const shownBells = $derived(showModel ? fittedBells : bells);
	const showLength = $derived(!showModel || step >= 1);
	const showWidth = $derived(!showModel || step >= 2);

	const proba = $derived.by(() => {
		if (!showModel) {
			const m = yours;
			return (x: number, y: number) => gaussianProba(m, [x, y]);
		}
		if (step === 0) return () => [0.5, 0.5];
		if (step === 1) return (x: number) => gaussianProba(fittedLength, [x]);
		return (x: number, y: number) => gaussianProba(fitted, [x, y]);
	});
	const accuracyOf = (f: (x: number, y: number) => number[], D: LabeledPoint[]) =>
		D.filter((p) => (f(p.x1, p.x2)[1] >= 0.5 ? 1 : 0) === p.label).length / D.length;
	const trainAcc = $derived(accuracyOf(proba, shellsTrain));
	const testAcc = $derived(accuracyOf(proba, shellsTest));
	const qdaF = (x: number, y: number) => qdaProba(qda, [x, y]);
	const qdaTrain = accuracyOf(qdaF, shellsTrain);
	const qdaTest = accuracyOf(qdaF, shellsTest);
	const nbAcc = (D: LabeledPoint[]) => accuracyOf((x, y) => gaussianProba(fitted, [x, y]), D);
	const corr = qda.covariances.map((c) => c[0][1] / Math.sqrt(c[0][0] * c[1][1]));

	const stepText = $derived(
		[
			L.step0,
			fill(L.step1, { v: pct(accuracyOf((x) => gaussianProba(fittedLength, [x]), shellsTrain)) }),
			fill(L.step2, { a: pct(nbAcc(shellsTrain)), b: pct(nbAcc(shellsTest)) }),
			fill(L.step3, { r0: fmt(lang, corr[0], 2), r1: fmt(lang, corr[1], 2) })
		][step]
	);

	// ---- Handles: centre, right (2 sd of the length), top (2 sd of the width) ------------------
	const handlesOf = (b: Bells): Point[] => [
		{ x: b.mx, y: b.my },
		{ x: b.mx + 2 * b.sx, y: b.my },
		{ x: b.mx, y: b.my + 2 * b.sy }
	];
	function setHandles(k: number, pts: Point[]) {
		const b = bells[k];
		const [c, r, u] = pts;
		// The spread handles sit right of and above the centre; keep them inside the plot.
		if (c.x !== b.mx || c.y !== b.my) {
			bells[k] = { ...b, mx: Math.min(c.x, XD[1] - 2 * b.sx), my: Math.min(c.y, YD[1] - 2 * b.sy) };
		} else if (r.x !== b.mx + 2 * b.sx || r.y !== b.my) {
			bells[k] = { ...b, sx: Math.max(MIN_SD, (r.x - b.mx) / 2) };
		} else if (u.y !== b.my + 2 * b.sy || u.x !== b.mx) {
			bells[k] = { ...b, sy: Math.max(MIN_SD, (u.y - b.my) / 2) };
		}
	}
	function describeHandle(k: number, i: number, p: Point) {
		const b = bells[k];
		const c = kindName(k);
		if (i === 0) return fill(L.handleC, { c, x: fmt(lang, p.x, 1), y: fmt(lang, p.y, 1) });
		if (i === 1) return fill(L.handleX, { c, v: fmt(lang, 2 * b.sx, 1) });
		return fill(L.handleY, { c, v: fmt(lang, 2 * b.sy, 1) });
	}

	function reset() {
		stepper.pause();
		bells = START.map((b) => ({ ...b }));
		stepper.load(STEPS, { play: false });
	}

	$effect(() => {
		code = pythonGaussian({
			train: shellsTrain,
			test: shellsTest,
			yours: bells.map((b) => ({
				means: [b.mx, b.my],
				sds: [b.sx, b.sy]
			}))
		});
	});

	// ---- Geometry -------------------------------------------------------------------------------
	const bell = (mean: number, sd: number, [a, b]: [number, number]) =>
		Array.from({ length: 121 }, (_, i) => {
			const v = a + ((b - a) * i) / 120;
			return { v, d: Math.exp(normalLogPdf(v, mean, sd * sd)) };
		});
	const peak = $derived(
		Math.max(
			...shownBells.flatMap((b) => [b.sx, b.sy]).map((s) => 1 / (s * Math.sqrt(2 * Math.PI)))
		)
	);

	/** Points of the tilted (full covariance) ellipse at k standard deviations. */
	function tiltedEllipse(k: number, n: number): Point[] {
		const [[a, b], [, c]] = qda.covariances[k];
		const l11 = Math.sqrt(a);
		const l21 = b / l11;
		const l22 = Math.sqrt(c - l21 * l21);
		const [mx, my] = qda.means[k];
		return Array.from({ length: 73 }, (_, i) => {
			const t = (2 * Math.PI * i) / 72;
			const u = Math.cos(t);
			const v = Math.sin(t);
			return { x: mx + n * l11 * u, y: my + n * (l21 * u + l22 * v) };
		});
	}
	function qdaBoundary(w: number, h: number): string[] {
		const nx = GRID_CELLS;
		const ny = Math.max(2, Math.round((nx * h) / Math.max(1, w)));
		const values = sampleGrid((x, y) => qdaF(x, y)[1] - 0.5, XD, YD, nx, ny);
		return contourPaths(values, nx, ny, [0], w, h);
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.62, 260), 400)));
	const MARGIN_SIDE = 86;
	const MAIN_MARGIN = { top: 8, right: 12, bottom: 44, left: 52 };

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const testOptions = $derived([
		{ value: 'off' as const, label: L.hide },
		{ value: 'on' as const, label: L.show }
	]);
	const legendItems = $derived([
		{ label: L.legC, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legM, color: 'var(--series-2)', kind: 'dot' as const },
		...(testPoints === 'on'
			? [{ label: L.legTest, color: 'var(--ink-2)', kind: 'ring' as const }]
			: []),
		...(showWidth ? [{ label: L.legEllipse, color: 'var(--ink)' }] : []),
		...(showModel && step === 3 ? [{ label: L.legTilt, color: 'var(--ink)', dashed: true }] : [])
	]);
	const fmt1 = (v: number) => fmt(lang, v, 1);
</script>

{#snippet points(xS: (v: number) => number, yS: (v: number) => number)}
	{#each shellsTrain as p, i (i)}
		{#if p.label === 0}
			<circle class="pt" cx={xS(p.x1)} cy={yS(p.x2)} r="4.5" fill="var(--series-1)" />
		{:else}
			<rect
				class="pt"
				x={xS(p.x1) - 4}
				y={yS(p.x2) - 4}
				width="8"
				height="8"
				fill="var(--series-2)"
			/>
		{/if}
	{/each}
	{#if testPoints === 'on'}
		{#each shellsTest as p, i (i)}
			{#if p.label === 0}
				<circle class="test" cx={xS(p.x1)} cy={yS(p.x2)} r="3" stroke="var(--series-1)" />
			{:else}
				<rect
					class="test"
					x={xS(p.x1) - 3}
					y={yS(p.x2) - 3}
					width="6"
					height="6"
					stroke="var(--series-2)"
				/>
			{/if}
		{/each}
	{/if}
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

{#if showModel}
	<PlayControls {stepper} />
{:else}
	<p class="note">{L.hint}</p>
{/if}
<div class="buttons">
	<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
</div>

<div class="main">
	<div class="plot" bind:clientWidth={boxWidth}>
		<div class="frame" style:grid-template-columns="minmax(0, 1fr) {MARGIN_SIDE}px">
			<div class="marg-top">
				<Chart
					label={L.topChart}
					height={84}
					margin={{ top: 6, right: MAIN_MARGIN.right, bottom: 2, left: MAIN_MARGIN.left }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(XD).range([0, innerWidth])}
						{@const d = scaleLinear()
							.domain([0, peak * 1.08])
							.range([innerHeight - 6, 0])}
						<line class="base" x1="0" x2={innerWidth} y1={innerHeight - 6} y2={innerHeight - 6} />
						{#each shellsTrain as p, i (i)}
							<line
								class="rug"
								x1={x(p.x1)}
								x2={x(p.x1)}
								y1={innerHeight - 6}
								y2={innerHeight}
								stroke={COLORS[p.label]}
							/>
						{/each}
						{#if showLength}
							{#each shownBells as b, k (k)}
								<Line
									points={bell(b.mx, b.sx, XD).map((q) => ({ x: q.v, y: q.d }))}
									xScale={x}
									yScale={d}
									color={COLORS[k]}
									width={2.2}
								/>
							{/each}
						{/if}
					{/snippet}
				</Chart>
			</div>
			<div></div>
			<div class="marg-main">
				<Chart label={L.chart} height={chartHeight} margin={MAIN_MARGIN}>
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
							boundary={!showModel || step > 0}
						/>
						<clipPath id="gnb-clip-{uid}">
							<rect
								x={inset}
								y={inset}
								width={Math.max(0, innerWidth - 2 * inset)}
								height={Math.max(0, innerHeight - 2 * inset)}
							/>
						</clipPath>
						<AxisY scale={yS} {innerWidth} label={L.yAxis} ticks={5} />
						<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} />
						<g clip-path="url(#gnb-clip-{uid})" aria-hidden="true">
							{#if showWidth}
								{#each shownBells as b, k (k)}
									{#each [1, 2] as n (n)}
										<ellipse
											class="ell"
											class:outer={n === 2}
											cx={x(b.mx)}
											cy={yS(b.my)}
											rx={Math.abs(x(b.mx + n * b.sx) - x(b.mx))}
											ry={Math.abs(yS(b.my) - yS(b.my + n * b.sy))}
											stroke={COLORS[k]}
										/>
									{/each}
								{/each}
							{/if}
							{#if showModel && step === 3}
								{#each [0, 1] as k (k)}
									<Line
										points={tiltedEllipse(k, 2)}
										xScale={x}
										yScale={yS}
										color="var(--ink)"
										dashed
										width={1.6}
									/>
								{/each}
								{#each qdaBoundary(innerWidth, innerHeight) as d, i (i)}
									<path class="qda" {d} />
								{/each}
							{/if}
						</g>
						{@render points(x, yS)}
						{#if !showModel}
							{#each bells as b, k (k)}
								<DraggablePoints
									bind:points={() => handlesOf(b), (p) => setHandles(k, p)}
									xScale={x}
									yScale={yS}
									{innerWidth}
									{innerHeight}
									stepX={0.5}
									stepY={0.5}
									radius={7}
									color={COLORS[k]}
									describe={(p) =>
										describeHandle(
											k,
											handlesOf(b).findIndex((h) => h.x === p.x && h.y === p.y),
											p
										)}
								/>
							{/each}
						{/if}
					{/snippet}
				</Chart>
			</div>
			<div class="marg-right">
				<Chart
					label={L.rightChart}
					height={chartHeight}
					margin={{ top: MAIN_MARGIN.top, right: 6, bottom: MAIN_MARGIN.bottom, left: 2 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const yS = scaleLinear().domain(YD).range([innerHeight, 0])}
						{@const d = scaleLinear()
							.domain([0, peak * 1.08])
							.range([6, innerWidth])}
						<line class="base" x1="6" x2="6" y1="0" y2={innerHeight} />
						{#each shellsTrain as p, i (i)}
							<line
								class="rug"
								x1="0"
								x2="6"
								y1={yS(p.x2)}
								y2={yS(p.x2)}
								stroke={COLORS[p.label]}
							/>
						{/each}
						{#if showWidth}
							{#each shownBells as b, k (k)}
								<Line
									points={bell(b.my, b.sy, YD).map((q) => ({ x: q.d, y: q.v }))}
									xScale={d}
									yScale={yS}
									color={COLORS[k]}
									width={2.2}
								/>
							{/each}
						{/if}
					{/snippet}
				</Chart>
			</div>
		</div>
		<Legend items={legendItems} />
	</div>

	<div class="readout">
		{#if showModel}
			<p class="eq">{fill(L.stepLabel, { i: step })}</p>
			<p class="note" role="status">{stepText}</p>
		{:else}
			<Scoreboard
				metric={L.nll}
				yours={yourNLL}
				best={fittedNLL}
				format={(v) => fmt(lang, v, 2)}
				tolerance={0.002}
			/>
			<p class="note">{L.nllNote}</p>
		{/if}
		<table class="grid">
			<caption class="label">{L.table}</caption>
			<thead>
				<tr>
					<th rowspan="2">{L.kind}</th>
					<th colspan="2">{L.lengthCol}</th>
					<th colspan="2">{L.widthCol}</th>
				</tr>
				<tr>
					<th>{L.mean}</th>
					<th>{L.sd}</th>
					<th>{L.mean}</th>
					<th>{L.sd}</th>
				</tr>
			</thead>
			<tbody>
				{#each shownBells as b, k (k)}
					<tr>
						<td><span class="swatch" style:background={COLORS[k]}></span>{kindName(k)}</td>
						<td class="tabular">{showLength ? fmt1(b.mx) : L.noFit}</td>
						<td class="tabular">{showLength ? fmt1(b.sx) : L.noFit}</td>
						<td class="tabular">{showWidth ? fmt1(b.my) : L.noFit}</td>
						<td class="tabular">{showWidth ? fmt1(b.sy) : L.noFit}</td>
					</tr>
				{/each}
			</tbody>
		</table>
		{#if !showModel || step > 0}
			<p class="note">{fill(L.trainAcc, { v: pct(trainAcc) })}</p>
			<p class="note">{fill(L.testAcc, { v: pct(testAcc) })}</p>
		{/if}
		{#if showModel && step === 3}
			<p class="note">{fill(L.qdaAcc, { a: pct(qdaTrain), b: pct(qdaTest) })}</p>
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
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.6fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.frame {
		display: grid;
		gap: 0;
	}
	.frame > div {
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
	.rug {
		stroke-width: 1.2;
	}
	.base {
		stroke: var(--border);
	}
	.ell {
		fill: none;
		stroke-width: 2;
	}
	.ell.outer {
		stroke-width: 1.2;
	}
	.qda {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.6;
		stroke-dasharray: 6 4;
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
		margin: 0;
		font-size: 0.9rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.grid {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	.grid caption {
		text-align: left;
		padding-bottom: 0.2rem;
	}
	.grid th {
		text-align: left;
		font-weight: 600;
		color: var(--ink-2);
		padding: 0.15rem 0.4rem;
		border-bottom: 1px solid var(--border);
	}
	.grid td {
		padding: 0.2rem 0.4rem;
		border-bottom: 1px solid var(--grid);
		white-space: nowrap;
	}
	.swatch {
		display: inline-block;
		width: 10px;
		height: 10px;
		border-radius: 2px;
		margin-right: 0.35rem;
	}
	@media (max-width: 760px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
