<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitPoly, msePoly, predictPoly } from '#lib/ml/poly.ts';
	import type { LinearModel } from '#lib/ml/linear.ts';
	import {
		CHARGE_DOMAIN,
		CHARGE_TIME_DOMAIN,
		CONSUMPTION_DOMAIN,
		fuelConsumption,
		minutesToU,
		phoneCharging,
		SPEED_DOMAIN,
		speedToU
	} from '#lib/data/synthetic.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const START_DEGREE = 2;
	const MAX_DEGREE = 11;
	const MSE_DOMAIN: [number, number] = [0.01, 1e10];

	type Example = 'fuel' | 'more' | 'charge';
	type Pt = { x: number; y: number; set: 'train' | 'test' };
	interface Setup {
		pts: Pt[];
		xDomain: [number, number];
		yDomain: [number, number];
		toU: (x: number) => number;
		start: number[];
		coefRange: (readonly [number, number])[];
		coefStep: number;
	}
	const fuelRange = [
		[0, 10],
		[-6, 6],
		[-6, 6],
		[-6, 6],
		[-6, 6]
	] as const;
	const fuelPts = (n: number) =>
		fuelConsumption(5, n).map((d) => ({ x: d.speed, y: d.consumption, set: d.set }));
	const SETUPS: Record<Example, Setup> = {
		fuel: {
			pts: fuelPts(30),
			xDomain: SPEED_DOMAIN,
			yDomain: CONSUMPTION_DOMAIN,
			toU: speedToU,
			start: [5, 0, 0, 0, 0],
			coefRange: [...fuelRange],
			coefStep: 0.05
		},
		more: {
			pts: fuelPts(120),
			xDomain: SPEED_DOMAIN,
			yDomain: CONSUMPTION_DOMAIN,
			toU: speedToU,
			start: [5, 0, 0, 0, 0],
			coefRange: [...fuelRange],
			coefStep: 0.05
		},
		charge: {
			pts: phoneCharging().map((d) => ({ x: d.minutes, y: d.charge, set: d.set })),
			xDomain: CHARGE_TIME_DOMAIN,
			yDomain: CHARGE_DOMAIN,
			toU: minutesToU,
			start: [50, 0, 0, 0, 0],
			coefRange: [
				[0, 110],
				[-80, 80],
				[-80, 80],
				[-80, 80],
				[-80, 80]
			],
			coefStep: 0.5
		}
	};
	const clipId = 'poly-clip';

	const text = {
		en: {
			degree: 'Degree',
			algoDegree: 'Degree of the fitted curve',
			coefs: [
				'Intercept b₀',
				'Coefficient b₁ (u)',
				'Coefficient b₂ (u²)',
				'Coefficient b₃ (u³)',
				'Coefficient b₄ (u⁴)'
			],
			hint: 'Choose a degree, then tune one slider per coefficient. u = (speed − 80) / 50.',
			xAxis: 'Speed (km/h)',
			yAxis: 'Consumption (l/100 km)',
			chart:
				'Scatter plot of speed against fuel consumption with training points, test points, your curve and, in Algorithm mode, the fitted polynomial.',
			legTrain: 'training data',
			legTest: 'test data (held out)',
			legYours: 'your curve',
			legModel: 'fitted curve',
			metricTrain: 'MSE on training data',
			metricTest: 'MSE on new data',
			trainHelp: 'What the fit sees and minimises.',
			testHelp: 'Test points the fit never saw.',
			sweep: 'Sweep the degree 0 → 11',
			sweepAgain: 'Sweep again',
			errChart:
				'Line chart on a logarithmic axis: training and test error against polynomial degree, with a marker at the current degree.',
			errTitle: 'Error by degree (log scale)',
			legErrTrain: 'training MSE',
			legErrTest: 'test MSE',
			degAxis: 'degree',
			big: 'Largest coefficient: {c}',
			outside: 'The curve leaves the plot between the points; only the part inside is shown.',
			equation: 'consumption ≈ {eq}',
			exFuel: 'Fuel, 15 cars',
			exMore: 'Fuel, 60 cars',
			exCharge: 'Phone charging',
			scenarioFuel:
				'Fuel consumption of 30 cars at different speeds. 15 are used for fitting, the other 15 are held out as test data.',
			scenarioMore:
				'The same curve and the same first 30 cars, plus 90 more: 60 for fitting, 60 held out.',
			scenarioCharge:
				'A phone on the charger: battery level against minutes. It charges fast at first, then ever slower, and never goes down. 15 points for fitting, 15 held out.',
			hintCharge: 'Choose a degree, then tune one slider per coefficient. u = (minutes − 60) / 60.',
			xAxisCharge: 'Minutes on the charger',
			yAxisCharge: 'Battery charge (%)',
			chartCharge:
				'Scatter plot of minutes on the charger against battery charge with training points, test points, your curve and, in Algorithm mode, the fitted polynomial.',
			equationCharge: 'charge ≈ {eq}'
		},
		de: {
			degree: 'Grad',
			algoDegree: 'Grad der angepassten Kurve',
			coefs: [
				'Achsenabschnitt b₀',
				'Koeffizient b₁ (u)',
				'Koeffizient b₂ (u²)',
				'Koeffizient b₃ (u³)',
				'Koeffizient b₄ (u⁴)'
			],
			hint: 'Wähle einen Grad und stell dann für jeden Koeffizienten einen Regler ein. u = (Tempo − 80) / 50.',
			xAxis: 'Tempo (km/h)',
			yAxis: 'Verbrauch (l/100 km)',
			chart:
				'Streudiagramm von Tempo gegen Kraftstoffverbrauch mit Trainingspunkten, Testpunkten, deiner Kurve und im Modus Algorithmus dem angepassten Polynom.',
			legTrain: 'Trainingsdaten',
			legTest: 'Testdaten (zurückgehalten)',
			legYours: 'deine Kurve',
			legModel: 'angepasste Kurve',
			metricTrain: 'MSE auf Trainingsdaten',
			metricTest: 'MSE auf neuen Daten',
			trainHelp: 'Das sieht und minimiert die Anpassung.',
			testHelp: 'Testpunkte, die die Anpassung nie gesehen hat.',
			sweep: 'Grad 0 → 11 durchlaufen',
			sweepAgain: 'Nochmal durchlaufen',
			errChart:
				'Liniendiagramm mit logarithmischer Achse: Trainings- und Testfehler gegen den Polynomgrad, mit einer Markierung beim aktuellen Grad.',
			errTitle: 'Fehler nach Grad (logarithmisch)',
			legErrTrain: 'Trainings-MSE',
			legErrTest: 'Test-MSE',
			degAxis: 'Grad',
			big: 'Größter Koeffizient: {c}',
			outside:
				'Die Kurve verlässt zwischen den Punkten das Diagramm; gezeigt wird nur der Teil darin.',
			equation: 'Verbrauch ≈ {eq}',
			exFuel: 'Verbrauch, 15 Autos',
			exMore: 'Verbrauch, 60 Autos',
			exCharge: 'Handy laden',
			scenarioFuel:
				'Kraftstoffverbrauch von 30 Autos bei verschiedenem Tempo. 15 dienen zum Anpassen, die anderen 15 werden als Testdaten zurückgehalten.',
			scenarioMore:
				'Dieselbe Kurve und dieselben ersten 30 Autos, dazu 90 weitere: 60 zum Anpassen, 60 zurückgehalten.',
			scenarioCharge:
				'Ein Handy am Ladegerät: Akkustand gegen Minuten. Es lädt erst schnell, dann immer langsamer, und der Stand sinkt nie. 15 Punkte zum Anpassen, 15 zurückgehalten.',
			hintCharge:
				'Wähle einen Grad und stell dann für jeden Koeffizienten einen Regler ein. u = (Minuten − 60) / 60.',
			xAxisCharge: 'Minuten am Ladegerät',
			yAxisCharge: 'Akkustand (%)',
			chartCharge:
				'Streudiagramm von Minuten am Ladegerät gegen Akkustand mit Trainingspunkten, Testpunkten, deiner Kurve und im Modus Algorithmus dem angepassten Polynom.',
			equationCharge: 'Akkustand ≈ {eq}'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	/** Every degree's fit and both errors, computed once (the error chart and the sweep need them all). */
	function prepare(setup: Setup) {
		const train = setup.pts.filter((d) => d.set === 'train');
		const test = setup.pts.filter((d) => d.set === 'test');
		const uTrain = train.map((d) => setup.toU(d.x));
		const yTrain = train.map((d) => d.y);
		const uTest = test.map((d) => setup.toU(d.x));
		const yTest = test.map((d) => d.y);
		const fits = Array.from({ length: MAX_DEGREE + 1 }, (_, d) => fitPoly(uTrain, yTrain, d));
		return {
			...setup,
			train,
			test,
			uTrain,
			yTrain,
			uTest,
			yTest,
			fits,
			trainErr: fits.map((m) => msePoly(m, uTrain, yTrain)),
			testErr: fits.map((m) => msePoly(m, uTest, yTest))
		};
	}
	const PREPARED = {
		fuel: prepare(SETUPS.fuel),
		more: prepare(SETUPS.more),
		charge: prepare(SETUPS.charge)
	};

	let example = $state<Example>('fuel');
	const cur = $derived(PREPARED[example]);
	const train = $derived(cur.train);
	const test = $derived(cur.test);
	const uTrain = $derived(cur.uTrain);
	const yTrain = $derived(cur.yTrain);
	const uTest = $derived(cur.uTest);
	const yTest = $derived(cur.yTest);
	const fits = $derived(cur.fits);
	const trainErr = $derived(cur.trainErr);
	const testErr = $derived(cur.testErr);
	const charge = $derived(example === 'charge');

	let mode = $state<'manual' | 'model'>('manual');
	let yoursDegree = $state(START_DEGREE);
	let coefs = $state([...SETUPS.fuel.start]);
	let algoDegree = $state(START_DEGREE);
	let swept = $state(false);
	const stepper = new Stepper({ interval: 600 });

	$effect(() => () => stepper.pause());

	const degree = $derived(swept ? stepper.index : algoDegree);
	function setDegree(v: number) {
		swept = false;
		stepper.pause();
		algoDegree = v;
	}
	function runSweep() {
		swept = true;
		stepper.load(MAX_DEGREE + 1);
	}

	const yoursModel = $derived<LinearModel>({
		intercept: coefs[0],
		weights: coefs.slice(1, yoursDegree + 1)
	});
	const yoursTrain = $derived(msePoly(yoursModel, uTrain, yTrain));
	const yoursTest = $derived(msePoly(yoursModel, uTest, yTest));
	const model = $derived(fits[degree]);

	function reset() {
		stepper.pause();
		swept = false;
		stepper.load(0, { play: false });
		yoursDegree = START_DEGREE;
		algoDegree = START_DEGREE;
		coefs = [...cur.start];
	}

	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}

	/** Sample a curve over the whole x range. */
	function curve(m: LinearModel) {
		const [s0, s1] = cur.xDomain;
		return Array.from({ length: 161 }, (_, i) => {
			const s = s0 + ((s1 - s0) * i) / 160;
			return { x: s, y: predictPoly(m, cur.toU(s)) };
		});
	}
	/** Does the curve leave the plot anywhere between the points? */
	const leaves = (m: LinearModel) =>
		curve(m).some((p) => p.y < cur.yDomain[0] || p.y > cur.yDomain[1]);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 420)));

	const exampleOptions = $derived([
		{ value: 'fuel' as const, label: L.exFuel },
		{ value: 'more' as const, label: L.exMore },
		{ value: 'charge' as const, label: L.exCharge }
	]);
	const scenario = $derived(
		{ fuel: L.scenarioFuel, more: L.scenarioMore, charge: L.scenarioCharge }[example]
	);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const degreeOptions = [0, 1, 2, 3, 4].map((d) => ({ value: d, label: String(d) }));

	const legendItems = $derived([
		...(mode === 'manual'
			? [{ label: L.legYours, color: 'var(--series-3)' }]
			: [{ label: L.legModel, color: 'var(--series-2)' }])
	]);
	const errLegend = $derived([
		{ label: L.legErrTrain, color: 'var(--series-1)' },
		{ label: L.legErrTest, color: 'var(--series-1)', dashed: true }
	]);

	const fmtAxis = (v: number) => v.toLocaleString(lang);
	const sup = (n: number) =>
		String(n).replace(/[-\d]/g, (c) => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'[c === '-' ? 0 : Number(c) + 1]);
	/** Plain decimals for small errors, scientific notation for the huge ones. */
	function fmtMse(v: number) {
		if (!Number.isFinite(v)) return '∞';
		if (v < 1000) return fmt(lang, v, v < 10 ? 2 : 1);
		const e = Math.floor(Math.log10(v));
		return `${fmt(lang, v / 10 ** e, 1)}·10${sup(e)}`;
	}
	const fmtPow = (v: number) => `10${sup(Math.round(Math.log10(v)))}`;
	const fmtCoef = (v: number) => fmt(lang, v, Math.abs(v) < 100 ? 2 : 0);

	function equation(m: LinearModel) {
		const terms = [fmt(lang, m.intercept, 2)];
		m.weights.forEach((w, k) => {
			const pow = k === 0 ? 'u' : `u${['²', '³', '⁴'][k - 1] ?? `^${k + 2}`}`;
			terms.push(`${w < 0 ? '−' : '+'} ${fmt(lang, Math.abs(w), 2)}·${pow}`);
		});
		return terms.join(' ');
	}
	const largest = $derived(Math.max(...model.weights.map((w) => Math.abs(w)), 0));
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
		<p class="note scenario">{scenario}</p>
	</div>
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'manual'}
		<div class="field">
			<span class="label">{L.degree}</span>
			<SegmentedControl label={L.degree} options={degreeOptions} bind:value={yoursDegree} />
		</div>
		<div class="controls">
			{#each cur.coefRange as range, k (k)}
				{#if k <= yoursDegree}
					<Slider
						label={L.coefs[k]}
						bind:value={coefs[k]}
						min={range[0]}
						max={range[1]}
						step={cur.coefStep}
						format={(v) => fmt(lang, v, 2)}
					/>
				{/if}
			{/each}
		</div>
		<p class="hint">{charge ? L.hintCharge : L.hint}</p>
	{:else}
		<div class="controls">
			<Slider
				label={L.algoDegree}
				bind:value={() => degree, setDegree}
				min={0}
				max={MAX_DEGREE}
				step={1}
				format={(v) => String(v)}
			/>
			<div class="buttons">
				<Button variant="primary" onclick={runSweep}>{swept ? L.sweepAgain : L.sweep}</Button>
			</div>
		</div>
		{#if swept}<PlayControls {stepper} />{/if}
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={charge ? L.chartCharge : L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(cur.xDomain).range([0, innerWidth])}
					{@const y = scaleLinear().domain(cur.yDomain).range([innerHeight, 0])}
					<defs>
						<clipPath id={clipId}>
							<rect x="0" y="0" width={innerWidth} height={innerHeight} />
						</clipPath>
					</defs>
					<AxisY
						scale={y}
						{innerWidth}
						label={charge ? L.yAxisCharge : L.yAxis}
						grid
						format={fmtAxis}
					/>
					<AxisX
						scale={x}
						{innerHeight}
						label={charge ? L.xAxisCharge : L.xAxis}
						ticks={6}
						format={fmtAxis}
					/>
					<g clip-path="url(#{clipId})">
						{#if mode === 'manual'}
							<Line
								points={curve(yoursModel)}
								xScale={x}
								yScale={y}
								color="var(--series-3)"
								width={2.5}
							/>
						{:else}
							<Line
								points={curve(model)}
								xScale={x}
								yScale={y}
								color="var(--series-2)"
								width={2.5}
							/>
						{/if}
					</g>
					{#each test as d, i (i)}
						<circle class="ring" cx={x(d.x)} cy={y(d.y)} r={example === 'more' ? 3.5 : 4.5} />
					{/each}
					{#each train as d, i (i)}
						<circle class="pt" cx={x(d.x)} cy={y(d.y)} r={example === 'more' ? 3.5 : 4.5} />
					{/each}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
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
		</div>

		<div class="readout">
			{#if mode === 'manual'}
				<Scoreboard
					metric={L.metricTrain}
					yours={yoursTrain}
					best={trainErr[yoursDegree]}
					format={fmtMse}
				/>
				<p class="note">{L.trainHelp}</p>
				<Scoreboard
					metric={L.metricTest}
					yours={yoursTest}
					best={testErr[yoursDegree]}
					format={fmtMse}
				/>
				<p class="note">{L.testHelp}</p>
				<p class="eq tabular">
					{fill(charge ? L.equationCharge : L.equation, { eq: equation(yoursModel) })}
				</p>
			{:else}
				<Scoreboard
					metric={L.metricTrain}
					yours={trainErr[degree]}
					yoursLabel={t(lang, 'fit.model')}
					yoursColor="var(--series-2)"
					best={null}
					format={fmtMse}
				/>
				<Scoreboard
					metric={L.metricTest}
					yours={testErr[degree]}
					yoursLabel={t(lang, 'fit.model')}
					yoursColor="var(--series-2)"
					best={null}
					format={fmtMse}
				/>
				<p class="eq tabular">{L.degree} {degree}</p>
				<p class="note">{fill(L.big, { c: fmtCoef(largest) })}</p>
				{#if leaves(model)}<p class="note">{L.outside}</p>{/if}
			{/if}
		</div>
	</div>

	{#if mode === 'model'}
		<div class="errbox">
			<p class="note title">{L.errTitle}</p>
			<Chart label={L.errChart} height={226} margin={{ top: 8, right: 16, bottom: 42, left: 56 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const sx = scaleLinear().domain([0, MAX_DEGREE]).range([0, innerWidth])}
					{@const sy = scaleLog().domain(MSE_DOMAIN).range([innerHeight, 0])}
					<AxisY
						scale={sy}
						{innerWidth}
						tickValues={[0.01, 1, 100, 1e4, 1e6, 1e8, 1e10]}
						format={fmtPow}
					/>
					<AxisX
						scale={sx}
						{innerHeight}
						label={L.degAxis}
						ticks={MAX_DEGREE}
						format={(v) => String(v)}
					/>
					<Line
						points={trainErr.map((v, d) => ({ x: d, y: v }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-1)"
					/>
					<Line
						points={testErr.map((v, d) => ({ x: d, y: v }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-1)"
						dashed
					/>
					<line class="marker" x1={sx(degree)} x2={sx(degree)} y1={0} y2={innerHeight} />
					<circle class="pt" cx={sx(degree)} cy={sy(trainErr[degree])} r="5" />
					<circle class="ring" cx={sx(degree)} cy={sy(testErr[degree])} r="5" />
				{/snippet}
			</Chart>
			<Legend items={errLegend} />
		</div>
	{/if}
</div>

<PythonPanel
	code={python({
		kind: charge ? 'charge' : 'fuel',
		xs: cur.pts.map((d) => d.x),
		ys: cur.pts.map((d) => d.y),
		isTest: cur.pts.map((d) => d.set === 'test'),
		degree: mode === 'model' ? degree : yoursDegree,
		coefs: coefs.slice(0, yoursDegree + 1)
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
		stroke-width: 2;
	}
	.marker {
		stroke: var(--ink-2);
		stroke-width: 1;
		stroke-dasharray: 2 3;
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
	.eq {
		font-weight: 700;
		margin: 0.25rem 0 0;
		overflow-wrap: anywhere;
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
