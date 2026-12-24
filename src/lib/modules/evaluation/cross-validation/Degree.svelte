<!--
	Second example of the cross-validation module: choosing the polynomial degree. You pick the
	degree from one split's validation curve; the algorithm sweeps the degree with K-fold CV.
-->
<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitPoly, msePoly, predictPoly } from '#lib/ml/poly.ts';
	import type { LinearModel } from '#lib/ml/linear.ts';
	import { expectedTestMse, kFold, meanOf, stdOf, validationCurve } from '#lib/ml/evaluation.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import {
		fuelConsumption,
		fuelTruth,
		speedToU,
		FUEL_NOISE_SD,
		SPEED_DOMAIN,
		CONSUMPTION_DOMAIN
	} from '#lib/data/synthetic.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonDegree } from './python.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	const MAX_DEGREE = 12;
	const DEGREES = Array.from({ length: MAX_DEGREE }, (_, i) => i + 1);
	const START_DEGREE = 1;
	const START_K = 5;
	const TEST_SIZE = 6;
	const K_OPTIONS = [5, 10, 30];
	const uid = $props.id();
	const clipId = `cvdeg-clip-${uid}`;

	const text = {
		en: {
			degree: 'Your degree',
			hint: 'Click a car (or focus it and press Space) to move it between training and validation set.',
			random: 'Random split (6 validation cars)',
			folds: 'Number of folds K',
			run: 'Sweep the degree with CV',
			runAgain: 'Run again',
			xAxis: 'Speed (km/h)',
			yAxis: 'Consumption (l/100 km)',
			chart:
				'Scatter plot of speed against fuel consumption for 30 cars, with the fitted polynomial. In the You mode validation cars are rings with their errors as dashed lines.',
			pointLabel: 'Car {i}: {s} km/h, {c} l/100 km, {role}. Press Space to switch.',
			roleTrain: 'training',
			roleTest: 'validation',
			legTrain: 'training cars',
			legTest: 'validation cars',
			legFitYou: 'fitted on the training cars',
			legFitAll: 'fitted on all 30 cars',
			legFolds: 'fits of the {k} folds',
			legTruth: 'true curve',
			truthShow: 'Show the truth',
			curveTitle: 'Error over the degree (log scale)',
			curveChartYou:
				'Line chart on a logarithmic axis: for each degree from 1 to 12 the training error on all 30 cars and the validation error of your split, with a marker at your degree.',
			curveChartAlgo:
				'Line chart on a logarithmic axis: for each degree swept so far the training error on all 30 cars, the error of each fold as small dots and the cross-validation mean as a line.',
			xDegree: 'degree',
			legTrainErr: 'training error (all 30 cars)',
			legVal: 'validation error of your split',
			legFoldErr: 'error of one fold',
			legCv: '{k}-fold CV (mean)',
			legTrueErr: 'true error',
			legPick: 'lowest point',
			metric: 'True error of the chosen degree',
			yours: 'Your degree ({d})',
			cvPick: '{k}-fold CV: degree {d}',
			scoreNote:
				'Lower is better. The true error is known only because the data are synthetic: the error of the polynomial fitted on all 30 cars, on new cars.',
			rowVal: 'Validation MSE of your split ({n} cars)',
			rowSplitPick: 'Lowest validation MSE of your split',
			rowTrainAll: 'Training MSE on all 30 cars',
			rowTrue: 'True error on new cars',
			rowCv: '{k}-fold CV estimate',
			rowBestTrue: 'Lowest true error',
			atDegree: 'degree {d}: {v}',
			invalid: 'Choose at least one validation car and leave at least 13 training cars.',
			pending: 'Press the button: cross-validation is run for every degree from 1 to 12.',
			stepTitle: 'Degree {d}: {k}-fold CV, {n} fits',
			foldTitle: 'Degree {d}, fold {f}: MSE {v}',
			meanTitle: 'Degree {d}: CV mean {v}'
		},
		de: {
			degree: 'Dein Grad',
			hint: 'Klick auf ein Auto (oder fokussiere es und drück die Leertaste), um es zwischen Trainings- und Validierungsmenge zu wechseln.',
			random: 'Zufälliger Split (6 Validierungsautos)',
			folds: 'Anzahl der Folds K',
			run: 'Grad per KV durchgehen',
			runAgain: 'Nochmal starten',
			xAxis: 'Tempo (km/h)',
			yAxis: 'Verbrauch (l/100 km)',
			chart:
				'Streudiagramm von Tempo gegen Kraftstoffverbrauch für 30 Autos mit dem angepassten Polynom. Im Modus Du sind Validierungsautos Ringe, ihre Fehler gestrichelte Linien.',
			pointLabel: 'Auto {i}: {s} km/h, {c} l/100 km, {role}. Leertaste zum Wechseln.',
			roleTrain: 'Training',
			roleTest: 'Validierung',
			legTrain: 'Trainingsautos',
			legTest: 'Validierungsautos',
			legFitYou: 'auf den Trainingsautos angepasst',
			legFitAll: 'auf allen 30 Autos angepasst',
			legFolds: 'Kurven der {k} Folds',
			legTruth: 'wahre Kurve',
			truthShow: 'Wahrheit zeigen',
			curveTitle: 'Fehler über dem Grad (logarithmisch)',
			curveChartYou:
				'Liniendiagramm mit logarithmischer Achse: für jeden Grad von 1 bis 12 der Trainingsfehler auf allen 30 Autos und der Validierungsfehler deines Splits, mit einer Markierung bei deinem Grad.',
			curveChartAlgo:
				'Liniendiagramm mit logarithmischer Achse: für jeden bisher durchlaufenen Grad der Trainingsfehler auf allen 30 Autos, der Fehler jedes Folds als kleine Punkte und der Mittelwert der Kreuzvalidierung als Linie.',
			xDegree: 'Grad',
			legTrainErr: 'Trainingsfehler (alle 30 Autos)',
			legVal: 'Validierungsfehler deines Splits',
			legFoldErr: 'Fehler eines Folds',
			legCv: '{k}-fache KV (Mittelwert)',
			legTrueErr: 'wahrer Fehler',
			legPick: 'tiefster Punkt',
			metric: 'Wahrer Fehler des gewählten Grads',
			yours: 'Dein Grad ({d})',
			cvPick: '{k}-fache KV: Grad {d}',
			scoreNote:
				'Niedriger ist besser. Der wahre Fehler ist nur bekannt, weil die Daten synthetisch sind: der Fehler des auf allen 30 Autos angepassten Polynoms auf neuen Autos. KV = Kreuzvalidierung.',
			rowVal: 'Validierungs-MSE deines Splits ({n} Autos)',
			rowSplitPick: 'Tiefster Validierungs-MSE deines Splits',
			rowTrainAll: 'Trainings-MSE auf allen 30 Autos',
			rowTrue: 'Wahrer Fehler auf neuen Autos',
			rowCv: 'Schätzung der {k}-fachen KV',
			rowBestTrue: 'Tiefster wahrer Fehler',
			atDegree: 'Grad {d}: {v}',
			invalid: 'Wähle mindestens ein Validierungsauto und lass mindestens 13 Trainingsautos übrig.',
			pending: 'Drück den Knopf: Die Kreuzvalidierung läuft für jeden Grad von 1 bis 12.',
			stepTitle: 'Grad {d}: {k}-fache KV, {n} Anpassungen',
			foldTitle: 'Grad {d}, Fold {f}: MSE {v}',
			meanTitle: 'Grad {d}: KV-Mittelwert {v}'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	// --- data and models -------------------------------------------------------------------
	const data = fuelConsumption();
	const N = data.length;
	const speeds = data.map((d) => d.speed);
	const cons = data.map((d) => d.consumption);
	const us = speeds.map(speedToU);
	const allIdx = Array.from({ length: N }, (_, i) => i);
	const complement = (test: number[]) => allIdx.filter((i) => !test.includes(i));

	function fitOn(train: number[], d: number): LinearModel | null {
		if (train.length < d + 1) return null;
		return fitPoly(
			train.map((i) => us[i]),
			train.map((i) => cons[i]),
			d
		);
	}
	function mseOn(m: LinearModel, idx: number[]) {
		return msePoly(
			m,
			idx.map((i) => us[i]),
			idx.map((i) => cons[i])
		);
	}
	const argmin = (v: number[]) =>
		v.reduce((best, x, i) => (Number.isFinite(x) && !(x >= v[best]) ? i : best), 0);

	/** The polynomial fitted on all 30 cars for every degree: its training and its true error. */
	const fullFits = DEGREES.map((d) => fitOn(allIdx, d)!);
	const trainAll = fullFits.map((m) => mseOn(m, allIdx));
	const trueErrs = fullFits.map((m) =>
		expectedTestMse((s) => predictPoly(m, speedToU(s)), fuelTruth, FUEL_NOISE_SD, SPEED_DOMAIN)
	);
	const bestTrue = argmin(trueErrs) + 1;

	function cvOf(k: number) {
		const splits = kFold(N, k);
		const vc = validationCurve(splits, DEGREES, (d, train, test) => {
			const m = fitOn(train, d)!;
			return { train: mseOn(m, train), test: mseOn(m, test) };
		});
		const means = vc.test.map(meanOf);
		return { splits, folds: vc.test, means, sds: vc.test.map(stdOf), pick: argmin(means) + 1 };
	}
	const cv5 = cvOf(5);

	function randomTest(seed: number): number[] {
		const rng = createRng(seed);
		const order = [...allIdx];
		for (let i = N - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[order[i], order[j]] = [order[j], order[i]];
		}
		return order.slice(0, TEST_SIZE).sort((a, b) => a - b);
	}

	// --- state -----------------------------------------------------------------------------
	const first = randomTest(1);
	let mode = $state<'manual' | 'model'>('manual');
	let degree = $state(START_DEGREE);
	let seed = $state(1);
	let testSet = $state<number[]>(first);
	let k = $state(START_K);
	let ran = $state(false);
	let showTruth = $state<'on' | 'off'>('off');
	const stepper = new Stepper({ interval: 700 });

	$effect(() => () => stepper.pause());
	$effect(() => {
		if (mode === 'manual') stepper.pause();
	});

	// You mode: one split, the validation error for every degree
	const trainSet = $derived(complement(testSet));
	const valid = $derived(testSet.length > 0 && trainSet.length > MAX_DEGREE);
	const valCurve = $derived(
		DEGREES.map((d) => {
			const m = valid ? fitOn(trainSet, d) : null;
			return m ? mseOn(m, testSet) : NaN;
		})
	);
	const splitPick = $derived(argmin(valCurve) + 1);
	const youModel = $derived(valid ? fitOn(trainSet, degree) : null);

	function toggle(i: number) {
		testSet = testSet.includes(i)
			? testSet.filter((j) => j !== i)
			: [...testSet, i].sort((a, b) => a - b);
	}
	function randomSplit() {
		seed += 1;
		testSet = randomTest(seed);
	}

	// Algorithm mode: step d runs K-fold CV at degree d (step 0 shows nothing yet)
	const cvRun = $derived(k === 5 ? cv5 : cvOf(k));
	const shownDeg = $derived(ran ? stepper.index : 0);
	const done = $derived(ran && stepper.atEnd);
	const foldModels = $derived(
		shownDeg > 0 ? cvRun.splits.map((s) => fitOn(s.train, shownDeg)!) : []
	);

	function resetRun() {
		ran = false;
		stepper.load(0, { play: false });
	}
	function setK(v: number) {
		k = v;
		resetRun();
	}
	function run() {
		ran = true;
		stepper.interval = k >= 30 ? 900 : 700;
		stepper.load(MAX_DEGREE + 1);
	}
	function reset() {
		stepper.pause();
		degree = START_DEGREE;
		k = START_K;
		seed = 1;
		testSet = first;
		showTruth = 'off';
		resetRun();
	}

	$effect(() => {
		code = pythonDegree({ speeds, consumptions: cons, mode, degree, testIdx: testSet, k });
	});

	// --- drawing helpers ---------------------------------------------------------------------
	function curve(m: LinearModel) {
		const [s0, s1] = SPEED_DOMAIN;
		return Array.from({ length: 161 }, (_, i) => {
			const s = s0 + ((s1 - s0) * i) / 160;
			return { x: s, y: predictPoly(m, speedToU(s)) };
		});
	}
	const truthCurve = Array.from({ length: 41 }, (_, i) => {
		const s = SPEED_DOMAIN[0] + ((SPEED_DOMAIN[1] - SPEED_DOMAIN[0]) * i) / 40;
		return { x: s, y: fuelTruth(s) };
	});

	const LOG_FLOOR = 0.03;
	function logDomain(values: number[]): [number, number] {
		const v = values.filter((x) => Number.isFinite(x) && x > 0);
		const lo = Math.max(Math.min(...v) / 1.5, LOG_FLOOR);
		const hi = Math.max(Math.max(...v) * 1.5, lo * 10);
		return [lo, hi];
	}
	function logTicks([lo, hi]: [number, number]) {
		const steps = hi / lo > 300 ? [1] : [1, 2, 5];
		const out: number[] = [];
		for (let p = Math.floor(Math.log10(lo)); p <= Math.ceil(Math.log10(hi)); p++)
			for (const s of steps) {
				const v = s * 10 ** p;
				if (v >= lo && v <= hi) out.push(Number(v.toPrecision(2)));
			}
		return out;
	}
	const sup = (n: number) =>
		String(n).replace(/[-\d]/g, (c) => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'[c === '-' ? 0 : Number(c) + 1]);
	function fmtMse(v: number) {
		if (!Number.isFinite(v)) return '–';
		if (v < 1e5) return fmt(lang, v, v < 1 ? 3 : v < 100 ? 2 : 0);
		const e = Math.floor(Math.log10(v));
		return `${fmt(lang, v / 10 ** e, 1)}·10${sup(e)}`;
	}
	const fmtAxis = (v: number) =>
		v < 1e5 ? v.toLocaleString(lang, { maximumFractionDigits: 3 }) : fmtMse(v);
	const fmtInt = (v: number) => String(v);
	const series = (vals: number[], upTo = vals.length) =>
		vals.slice(0, upTo).flatMap((y, i) => (Number.isFinite(y) ? [{ x: i + 1, y }] : []));

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 420)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const kOptions = K_OPTIONS.map((v) => ({ value: v, label: v === 30 ? '30 (LOO)' : String(v) }));
	const onOff = $derived([
		{ value: 'on' as const, label: lang === 'de' ? 'an' : 'on' },
		{ value: 'off' as const, label: lang === 'de' ? 'aus' : 'off' }
	]);

	const mainLegend = $derived([
		{ label: mode === 'manual' ? L.legFitYou : L.legFitAll, color: 'var(--series-2)' },
		...(mode === 'model' && shownDeg > 0
			? [{ label: fill(L.legFolds, { k }), color: 'var(--series-2)', opacity: 0.3 }]
			: []),
		...(showTruth === 'on' ? [{ label: L.legTruth, color: 'var(--ink-2)', dashed: true }] : [])
	]);
	const curveLegend = $derived([
		{ label: L.legTrainErr, color: 'var(--series-1)' },
		...(mode === 'manual'
			? [{ label: L.legVal, color: 'var(--series-3)' }]
			: [
					{ label: L.legFoldErr, color: 'var(--series-2)', kind: 'dot' as const, opacity: 0.4 },
					{ label: fill(L.legCv, { k }), color: 'var(--series-2)' }
				]),
		...(mode === 'manual' || done
			? [{ label: L.legPick, color: 'var(--ink)', kind: 'ring' as const }]
			: []),
		...(showTruth === 'on' ? [{ label: L.legTrueErr, color: 'var(--ink-2)', dashed: true }] : [])
	]);
	const curveValues = $derived(
		mode === 'manual'
			? [...trainAll, ...valCurve, ...(showTruth === 'on' ? trueErrs : [])]
			: [...trainAll, ...cvRun.folds.flat(), ...(showTruth === 'on' ? trueErrs : [])]
	);
</script>

<div class="top">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>
	<div class="field">
		<span class="label">{L.truthShow}</span>
		<SegmentedControl label={L.truthShow} options={onOff} bind:value={showTruth} />
	</div>
</div>

{#if mode === 'manual'}
	<div class="controls">
		<Slider
			label={L.degree}
			bind:value={degree}
			min={1}
			max={MAX_DEGREE}
			step={1}
			format={(v) => String(v)}
		/>
	</div>
	<div class="buttons">
		<Button variant="primary" onclick={randomSplit}>{L.random}</Button>
	</div>
	<p class="hint">{L.hint}</p>
{:else}
	<div class="controls">
		<div class="field">
			<span class="label">{L.folds}</span>
			<SegmentedControl label={L.folds} options={kOptions} bind:value={() => k, setK} />
		</div>
		<div class="buttons">
			<Button variant="primary" onclick={run}>{ran ? L.runAgain : L.run}</Button>
		</div>
	</div>
	{#if ran}<PlayControls {stepper} />{/if}
{/if}
<div class="buttons">
	<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
</div>

<div class="main">
	<div class="plot" bind:clientWidth={boxWidth}>
		<Chart label={L.chart} height={chartHeight}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain(SPEED_DOMAIN).range([0, innerWidth])}
				{@const y = scaleLinear().domain(CONSUMPTION_DOMAIN).range([innerHeight, 0])}
				{@const shownModel =
					mode === 'manual' ? youModel : shownDeg > 0 ? fullFits[shownDeg - 1] : null}
				{@const testIdx = mode === 'manual' ? testSet : []}
				<defs>
					<clipPath id={clipId}>
						<rect x="0" y="0" width={innerWidth} height={innerHeight} />
					</clipPath>
				</defs>
				<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtAxis} />
				<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtAxis} />
				<g clip-path="url(#{clipId})">
					{#if showTruth === 'on'}
						<Line points={truthCurve} xScale={x} yScale={y} color="var(--ink-2)" dashed width={2} />
					{/if}
					{#each foldModels as m, i (i)}
						<g opacity="0.3">
							<Line points={curve(m)} xScale={x} yScale={y} color="var(--series-2)" width={1.5} />
						</g>
					{/each}
					{#if shownModel}
						{#each testIdx as i (i)}
							<line
								class="miss"
								x1={x(speeds[i])}
								x2={x(speeds[i])}
								y1={y(cons[i])}
								y2={y(predictPoly(shownModel, us[i]))}
							/>
						{/each}
						<Line
							points={curve(shownModel)}
							xScale={x}
							yScale={y}
							color="var(--series-2)"
							width={2.5}
						/>
					{/if}
				</g>
				{#each data as d, i (i)}
					{@const isTest = testIdx.includes(i)}
					{#if mode === 'manual'}
						<g
							class="hit"
							role="checkbox"
							aria-checked={isTest}
							tabindex="0"
							aria-label={fill(L.pointLabel, {
								i: i + 1,
								s: d.speed,
								c: fmt(lang, d.consumption, 2),
								role: isTest ? L.roleTest : L.roleTrain
							})}
							onclick={() => toggle(i)}
							onkeydown={(e) => {
								if (e.key === ' ' || e.key === 'Enter') {
									e.preventDefault();
									toggle(i);
								}
							}}
						>
							<circle class="halo" cx={x(d.speed)} cy={y(d.consumption)} r="11" />
							<circle
								class={isTest ? 'ring' : 'pt'}
								cx={x(d.speed)}
								cy={y(d.consumption)}
								r="4.5"
							/>
						</g>
					{:else}
						<circle class="pt" cx={x(d.speed)} cy={y(d.consumption)} r="4.5" />
					{/if}
				{/each}
			{/snippet}
		</Chart>
		<Legend items={mainLegend} />
		{#if mode === 'manual'}
			<ul class="keys">
				<li>
					<svg width="18" height="12" aria-hidden="true"
						><circle cx="9" cy="6" r="4.5" class="pt" /></svg
					>{L.legTrain}
				</li>
				<li>
					<svg width="18" height="12" aria-hidden="true"
						><circle cx="9" cy="6" r="4.5" class="ring" /></svg
					>{L.legTest}
				</li>
			</ul>
		{/if}
	</div>

	<div class="readout">
		{#if mode === 'manual'}
			{#if valid}
				<Scoreboard
					metric={L.metric}
					yoursLabel={fill(L.yours, { d: degree })}
					bestLabel={fill(L.cvPick, { k: 5, d: cv5.pick })}
					yours={trueErrs[degree - 1]}
					best={trueErrs[cv5.pick - 1]}
					showGap={false}
					format={fmtMse}
				/>
				<p class="note">{L.scoreNote}</p>
				<dl class="rows tabular">
					<dt>{fill(L.rowVal, { n: testSet.length })}</dt>
					<dd>{fmtMse(valCurve[degree - 1])}</dd>
					<dt>{L.rowSplitPick}</dt>
					<dd>{fill(L.atDegree, { d: splitPick, v: fmtMse(valCurve[splitPick - 1]) })}</dd>
					<dt>{L.rowTrainAll}</dt>
					<dd>{fmtMse(trainAll[degree - 1])}</dd>
					{#if showTruth === 'on'}
						<dt>{L.rowTrue}</dt>
						<dd>{fmtMse(trueErrs[degree - 1])}</dd>
					{/if}
				</dl>
			{:else}
				<p class="note">{L.invalid}</p>
			{/if}
		{:else if done}
			<Scoreboard
				metric={L.metric}
				yoursLabel={fill(L.yours, { d: degree })}
				bestLabel={fill(L.cvPick, { k, d: cvRun.pick })}
				yours={trueErrs[degree - 1]}
				best={trueErrs[cvRun.pick - 1]}
				showGap={false}
				format={fmtMse}
			/>
			<p class="note">{L.scoreNote}</p>
			<dl class="rows tabular">
				<dt>{fill(L.rowCv, { k })}</dt>
				<dd>
					{fill(L.atDegree, { d: cvRun.pick, v: fmtMse(cvRun.means[cvRun.pick - 1]) })}
				</dd>
				<dt>{L.rowBestTrue}</dt>
				<dd>{fill(L.atDegree, { d: bestTrue, v: fmtMse(trueErrs[bestTrue - 1]) })}</dd>
			</dl>
		{:else if shownDeg > 0}
			<p class="eq">{fill(L.stepTitle, { d: shownDeg, k, n: k })}</p>
			<dl class="rows tabular">
				<dt>{fill(L.rowCv, { k })}</dt>
				<dd>{fmtMse(cvRun.means[shownDeg - 1])} ± {fmtMse(cvRun.sds[shownDeg - 1])}</dd>
				<dt>{L.rowTrainAll}</dt>
				<dd>{fmtMse(trainAll[shownDeg - 1])}</dd>
				{#if showTruth === 'on'}
					<dt>{L.rowTrue}</dt>
					<dd>{fmtMse(trueErrs[shownDeg - 1])}</dd>
				{/if}
			</dl>
		{:else}
			<p class="note">{L.pending}</p>
		{/if}
	</div>
</div>

<div class="estbox">
	<p class="note title">{L.curveTitle}</p>
	<Chart
		label={mode === 'manual' ? L.curveChartYou : L.curveChartAlgo}
		height={250}
		margin={{ top: 10, right: 16, bottom: 40, left: 60 }}
	>
		{#snippet children({ innerWidth, innerHeight })}
			{@const sx = scaleLinear()
				.domain([0.5, MAX_DEGREE + 0.5])
				.range([0, innerWidth])}
			{@const dom = logDomain(curveValues)}
			{@const sy = scaleLog().domain(dom).range([innerHeight, 0]).clamp(true)}
			{@const upTo = mode === 'manual' ? MAX_DEGREE : shownDeg}
			<AxisY scale={sy} {innerWidth} tickValues={logTicks(dom)} format={fmtAxis} />
			<AxisX scale={sx} {innerHeight} label={L.xDegree} tickValues={DEGREES} format={fmtInt} />
			{#if showTruth === 'on'}
				<Line
					points={series(trueErrs)}
					xScale={sx}
					yScale={sy}
					color="var(--ink-2)"
					dashed
					width={2}
				/>
			{/if}
			<Line
				points={series(trainAll, upTo)}
				xScale={sx}
				yScale={sy}
				color="var(--series-1)"
				width={2}
			/>
			{#if mode === 'manual'}
				{#if valid}
					<RuleX value={degree} xScale={sx} {innerHeight} color="var(--series-3)" />
					<Line
						points={series(valCurve)}
						xScale={sx}
						yScale={sy}
						color="var(--series-3)"
						width={2}
					/>
					{#each valCurve as v, i (i)}
						{#if Number.isFinite(v)}
							<circle
								class="val"
								class:current={i + 1 === degree}
								cx={sx(i + 1)}
								cy={sy(v)}
								r="4.5"
							>
								<title>{fill(L.atDegree, { d: i + 1, v: fmtMse(v) })}</title>
							</circle>
						{/if}
					{/each}
					<circle class="pick" cx={sx(splitPick)} cy={sy(valCurve[splitPick - 1])} r="9" />
				{/if}
			{:else}
				{#each cvRun.folds.slice(0, upTo) as fs, i (i)}
					{#each fs as v, f (f)}
						<circle class="fold" cx={sx(i + 1)} cy={sy(v)} r="2.5">
							<title>{fill(L.foldTitle, { d: i + 1, f: f + 1, v: fmtMse(v) })}</title>
						</circle>
					{/each}
				{/each}
				<Line
					points={series(cvRun.means, upTo)}
					xScale={sx}
					yScale={sy}
					color="var(--series-2)"
					width={2}
				/>
				{#each cvRun.means.slice(0, upTo) as v, i (i)}
					<circle
						class="mean"
						class:current={i + 1 === shownDeg && !done}
						cx={sx(i + 1)}
						cy={sy(v)}
						r="4.5"
					>
						<title>{fill(L.meanTitle, { d: i + 1, v: fmtMse(v) })}</title>
					</circle>
				{/each}
				{#if done}
					<circle class="pick" cx={sx(cvRun.pick)} cy={sy(cvRun.means[cvRun.pick - 1])} r="9" />
				{/if}
			{/if}
		{/snippet}
	</Chart>
	<Legend items={curveLegend} />
</div>

<style>
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		align-items: end;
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
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.hint {
		margin: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.ring {
		fill: var(--surface);
		stroke: var(--series-1);
		stroke-width: 2.5;
	}
	.miss {
		stroke: var(--series-2);
		stroke-width: 1.5;
		stroke-dasharray: 3 2;
	}
	.hit {
		cursor: pointer;
		outline: none;
	}
	.halo {
		fill: transparent;
		stroke: none;
	}
	.hit:focus-visible .halo {
		stroke: var(--accent);
		stroke-width: 2;
	}
	.val {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.val.current,
	.mean.current {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.fold {
		fill: color-mix(in srgb, var(--series-2) 40%, transparent);
	}
	.mean {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.pick {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
	}
	.keys {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1rem;
		list-style: none;
		margin: 0.25rem 0 0;
		padding: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.keys li {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.rows {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.25rem 1rem;
		margin: 0;
		font-size: 0.9rem;
	}
	.rows dt {
		color: var(--ink-2);
	}
	.rows dd {
		margin: 0;
		font-weight: 700;
		text-align: right;
	}
	.eq {
		font-weight: 700;
		margin: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.title {
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
