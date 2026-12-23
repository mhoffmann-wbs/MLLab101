<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitLinear, mseLinear, type LinearModel } from '#lib/ml/linear.ts';
	import { polynomialFeatures, powerColumns } from '#lib/ml/features.ts';
	import { bikeHours, bikeTruth, BIKE_TRAIN_SIZE, BIKE_TEMP_DOMAIN } from '#lib/data/features.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const MAX_DEGREE = 5;
	const NAMES = ['t', 'w'];
	/** The palette: exponents of [t, w] for each candidate column. */
	const PALETTE = [
		[1, 0],
		[0, 1],
		[2, 0],
		[1, 1],
		[0, 2],
		[3, 0],
		[2, 1]
	];
	const START = [true, true, false, false, false, false, false];
	const clipId = 'polyfeat-clip';

	const text = {
		en: {
			palette: 'Columns of your model',
			paletteHint:
				'Switch columns on and off. The model fits the best weights for exactly these columns.',
			trueCurve: 'True curve',
			show: 'show',
			hide: 'hide',
			xAxis: 'Temperature t (°C)',
			yAxis: 'Rentals per hour',
			chart:
				'Scatter plot of temperature against bike rentals. Workdays are circles, weekend days squares; filled marks are training hours, hollow marks test hours. Your fitted curves for workdays and weekends are drawn, and in Algorithm mode the fitted polynomial.',
			legWork: 'workday (w = 0)',
			legWeekend: 'weekend (w = 1)',
			legTrain: 'training hour',
			legTest: 'test hour',
			legTrue: 'true curve',
			shapes: 'Circle = workday, square = weekend',
			metricTest: 'Test RMSE (rentals)',
			metricTrain: 'Train RMSE (rentals)',
			trainLine: 'Train RMSE {a}, test RMSE {b}',
			equation: 'rentals ≈ {eq}',
			noColumns: 'No column selected: the model predicts the mean.',
			w2Hint:
				'For a 0/1 column, w² = w: the two columns are identical. The weight is split between them (the minimum-norm solution, as in scikit-learn) and the predictions do not change.',
			degree: 'Degree',
			degree2: 'degree 2',
			interaction: 'Only interactions (no powers)',
			off: 'off',
			on: 'on',
			columns: 'Generated columns ({n})',
			columnsNote: 'Same order as scikit-learn’s get_feature_names_out.',
			algoFit: 'Fitted curve',
			errTitle: 'RMSE by degree',
			errChart:
				'Line chart of training and test RMSE against polynomial degree 1 to 5, with a marker at the current degree.',
			legErrTrain: 'train RMSE',
			legErrTest: 'test RMSE',
			degAxis: 'degree',
			floor: 'The noise has a standard deviation of 10, so about 10 is the floor.'
		},
		de: {
			palette: 'Spalten deines Modells',
			paletteHint:
				'Schalte Spalten ein und aus. Das Modell passt die besten Gewichte genau für diese Spalten an.',
			trueCurve: 'Wahre Kurve',
			show: 'zeigen',
			hide: 'ausblenden',
			xAxis: 'Temperatur t (°C)',
			yAxis: 'Ausleihen pro Stunde',
			chart:
				'Streudiagramm von Temperatur gegen Leihradausleihen. Werktage sind Kreise, Wochenendtage Quadrate; gefüllte Marken sind Trainingsstunden, hohle Marken Teststunden. Gezeichnet sind deine angepassten Kurven für Werktage und Wochenenden und im Modus Algorithmus das angepasste Polynom.',
			legWork: 'Werktag (w = 0)',
			legWeekend: 'Wochenende (w = 1)',
			legTrain: 'Trainingsstunde',
			legTest: 'Teststunde',
			legTrue: 'wahre Kurve',
			shapes: 'Kreis = Werktag, Quadrat = Wochenende',
			metricTest: 'Test-RMSE (Ausleihen)',
			metricTrain: 'Train-RMSE (Ausleihen)',
			trainLine: 'Train-RMSE {a}, Test-RMSE {b}',
			equation: 'Ausleihen ≈ {eq}',
			noColumns: 'Keine Spalte gewählt: Das Modell sagt den Mittelwert voraus.',
			w2Hint:
				'Bei einer 0/1-Spalte gilt w² = w: Die beiden Spalten sind identisch. Das Gewicht wird auf beide verteilt (die Lösung mit minimaler Norm, wie in scikit-learn), und die Vorhersagen ändern sich nicht.',
			degree: 'Grad',
			degree2: 'Grad 2',
			interaction: 'Nur Wechselwirkungen (keine Potenzen)',
			off: 'aus',
			on: 'an',
			columns: 'Erzeugte Spalten ({n})',
			columnsNote: 'Gleiche Reihenfolge wie bei get_feature_names_out in scikit-learn.',
			algoFit: 'Angepasste Kurve',
			errTitle: 'RMSE nach Grad',
			errChart:
				'Liniendiagramm von Trainings- und Test-RMSE gegen den Polynomgrad 1 bis 5, mit einer Markierung beim aktuellen Grad.',
			legErrTrain: 'Train-RMSE',
			legErrTest: 'Test-RMSE',
			degAxis: 'Grad',
			floor: 'Das Rauschen hat eine Standardabweichung von 10, etwa 10 ist also die Untergrenze.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const rows = bikeHours();
	const X = rows.map((r) => [r.temp, r.weekend]);
	const y = rows.map((r) => r.rentals);
	const XTrain = X.slice(0, BIKE_TRAIN_SIZE);
	const XTest = X.slice(BIKE_TRAIN_SIZE);
	const yTrain = y.slice(0, BIKE_TRAIN_SIZE);
	const yTest = y.slice(BIKE_TRAIN_SIZE);
	const Y_DOMAIN: [number, number] = [0, Math.ceil((Math.max(...y) + 10) / 50) * 50];

	const sup = (n: number) => String(n).replace(/\d/g, (c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]);
	/** "t^2" -> "t²", "t w" -> "t·w". */
	const pretty = (name: string) =>
		name.replace(/\^(\d+)/g, (_, n) => sup(Number(n))).replace(/ /g, '·');
	const colName = (pw: number[]) =>
		pretty(
			pw.flatMap((e, j) => (e === 0 ? [] : [e === 1 ? NAMES[j] : `${NAMES[j]}^${e}`])).join(' ')
		);

	interface Fit {
		model: LinearModel;
		powers: number[][];
		names: string[];
		train: number;
		test: number;
	}
	function fitPowers(powers: number[][], names: string[]): Fit {
		const Ztr = powerColumns(XTrain, powers);
		const Zte = powerColumns(XTest, powers);
		const model: LinearModel = powers.length
			? fitLinear(Ztr, yTrain)
			: { weights: [], intercept: yTrain.reduce((s, v) => s + v, 0) / yTrain.length };
		return {
			model,
			powers,
			names,
			train: Math.sqrt(mseLinear(model, Ztr, yTrain)),
			test: Math.sqrt(mseLinear(model, Zte, yTest))
		};
	}

	/** The algorithm's fits for every degree, with and without powers, computed once. */
	function algoFit(degree: number, interactionOnly: boolean): Fit {
		const { powers, names } = polynomialFeatures(X, degree, {
			includeBias: false,
			interactionOnly,
			names: NAMES
		});
		return fitPowers(powers, names.map(pretty));
	}
	const algoFits = {
		off: Array.from({ length: MAX_DEGREE }, (_, d) => algoFit(d + 1, false)),
		on: Array.from({ length: MAX_DEGREE }, (_, d) => algoFit(d + 1, true))
	};
	const reference = algoFits.off[1];

	let mode = $state<'manual' | 'model'>('manual');
	let chosen = $state([...START]);
	let showTrue = $state<'off' | 'on'>('off');
	let degree = $state(2);
	let interactionOnly = $state<'off' | 'on'>('off');

	const yoursPowers = $derived(PALETTE.filter((_, i) => chosen[i]));
	const yours = $derived(
		fitPowers(
			yoursPowers,
			yoursPowers.map((p) => colName(p))
		)
	);
	const algo = $derived(algoFits[interactionOnly][degree - 1]);
	const current = $derived(mode === 'manual' ? yours : algo);
	const color = $derived(mode === 'manual' ? 'var(--series-3)' : 'var(--series-2)');
	const w2Clash = $derived(chosen[4]);

	function reset() {
		chosen = [...START];
		showTrue = 'off';
		degree = 2;
		interactionOnly = 'off';
	}

	/** A fitted curve over the temperature range, for a fixed weekend value. */
	function curve(f: Fit, weekend: number) {
		const [t0, t1] = BIKE_TEMP_DOMAIN;
		return Array.from({ length: 71 }, (_, i) => {
			const tt = t0 + ((t1 - t0) * i) / 70;
			const [z] = powerColumns([[tt, weekend]], f.powers);
			return { x: tt, y: f.model.intercept + f.model.weights.reduce((s, w, j) => s + w * z[j], 0) };
		});
	}
	const truth = (weekend: number) =>
		Array.from({ length: 71 }, (_, i) => {
			const tt = (BIKE_TEMP_DOMAIN[1] * i) / 70;
			return { x: tt, y: bikeTruth(tt, weekend) };
		});

	/** Three significant digits, so 43 000-sized columns do not drown the equation in decimals. */
	function fmtCoef(v: number) {
		const a = Math.abs(v);
		if (a === 0) return '0';
		const e = Math.floor(Math.log10(a));
		if (e <= -5) return v < 0 ? '−0' : '0';
		if (e >= 3) return fmt(lang, a, 0);
		return fmt(lang, a, Math.max(0, 2 - e));
	}
	function equation(f: Fit) {
		const parts = [fmtCoef(f.model.intercept).replace('−', '')];
		const first = f.model.intercept < 0 ? '−' + parts[0] : parts[0];
		const terms = f.model.weights.map(
			(w, j) => `${w < 0 ? '−' : '+'} ${fmtCoef(w).replace('−', '')}·${f.names[j]}`
		);
		return [first, ...terms].join(' ');
	}
	const fmtRmse = (v: number) => fmt(lang, v, 1);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.68, 280), 400)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const toggleOptions = $derived([
		{ value: 'off' as const, label: L.off },
		{ value: 'on' as const, label: L.on }
	]);
	const legendItems = $derived([
		{ label: L.legWork, color },
		{ label: L.legWeekend, color, dashed: true },
		...(showTrue === 'on' ? [{ label: L.legTrue, color: 'var(--ink-2)' }] : [])
	]);
	const errLegend = $derived([
		{ label: L.legErrTrain, color: 'var(--series-2)' },
		{ label: L.legErrTest, color: 'var(--series-2)', dashed: true }
	]);

	const trainRows = rows.slice(0, BIKE_TRAIN_SIZE);
	const testRows = rows.slice(BIKE_TRAIN_SIZE);
	const SQ = 4.5;
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'manual'}
		<div class="field">
			<span class="label" id="pf-palette">{L.palette}</span>
			<div class="chips" role="group" aria-labelledby="pf-palette">
				{#each PALETTE as pw, i (i)}
					<button
						type="button"
						class="chip"
						aria-pressed={chosen[i]}
						onclick={() => (chosen[i] = !chosen[i])}>{colName(pw)}</button
					>
				{/each}
			</div>
			<p class="hint">{L.paletteHint}</p>
		</div>
	{:else}
		<div class="controls">
			<Slider
				label={L.degree}
				bind:value={degree}
				min={1}
				max={MAX_DEGREE}
				step={1}
				format={(v) => String(v)}
			/>
			<div class="field">
				<span class="label">{L.interaction}</span>
				<SegmentedControl
					label={L.interaction}
					options={toggleOptions}
					bind:value={interactionOnly}
				/>
			</div>
		</div>
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		<div class="inline">
			<span class="label">{L.trueCurve}</span>
			<SegmentedControl label={L.trueCurve} options={toggleOptions} bind:value={showTrue} />
		</div>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(BIKE_TEMP_DOMAIN).range([0, innerWidth])}
					{@const yy = scaleLinear().domain(Y_DOMAIN).range([innerHeight, 0])}
					<defs>
						<clipPath id={clipId}>
							<rect x="0" y="0" width={innerWidth} height={innerHeight} />
						</clipPath>
					</defs>
					<AxisY scale={yy} {innerWidth} label={L.yAxis} grid />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={7} />
					<g clip-path="url(#{clipId})">
						{#if showTrue === 'on'}
							<Line points={truth(0)} xScale={x} yScale={yy} color="var(--ink-2)" width={1.5} />
							<Line
								points={truth(1)}
								xScale={x}
								yScale={yy}
								color="var(--ink-2)"
								width={1.5}
								dashed
							/>
						{/if}
						<Line points={curve(current, 0)} xScale={x} yScale={yy} {color} width={2.5} />
						<Line points={curve(current, 1)} xScale={x} yScale={yy} {color} width={2.5} dashed />
					</g>
					{#each trainRows as d, i (i)}
						{#if d.weekend}
							<rect
								class="pt"
								x={x(d.temp) - SQ}
								y={yy(d.rentals) - SQ}
								width={2 * SQ}
								height={2 * SQ}
							/>
						{:else}
							<circle class="pt" cx={x(d.temp)} cy={yy(d.rentals)} r={SQ} />
						{/if}
					{/each}
					{#each testRows as d, i (i)}
						{#if d.weekend}
							<rect
								class="ring"
								x={x(d.temp) - SQ}
								y={yy(d.rentals) - SQ}
								width={2 * SQ}
								height={2 * SQ}
							/>
						{:else}
							<circle class="ring" cx={x(d.temp)} cy={yy(d.rentals)} r={SQ} />
						{/if}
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
				<li>{L.shapes}</li>
			</ul>
		</div>

		<div class="readout">
			{#if mode === 'manual'}
				<Scoreboard
					metric={L.metricTest}
					yours={yours.test}
					best={reference.test}
					bestLabel={`${t(lang, 'fit.model')} (${L.degree2})`}
					showGap={false}
					format={fmtRmse}
				/>
				<p class="note">{fill(L.trainLine, { a: fmtRmse(yours.train), b: fmtRmse(yours.test) })}</p>
				<p class="eq tabular">
					{yoursPowers.length ? fill(L.equation, { eq: equation(yours) }) : L.noColumns}
				</p>
				{#if w2Clash}<p class="note">{L.w2Hint}</p>{/if}
			{:else}
				<Scoreboard
					metric={L.metricTest}
					yours={algo.test}
					yoursLabel={t(lang, 'fit.model')}
					yoursColor="var(--series-2)"
					best={null}
					format={fmtRmse}
				/>
				<p class="note">{fill(L.trainLine, { a: fmtRmse(algo.train), b: fmtRmse(algo.test) })}</p>
				{#if algo.names.length <= 5}
					<p class="eq tabular">{fill(L.equation, { eq: equation(algo) })}</p>
				{/if}
			{/if}
		</div>
	</div>

	{#if mode === 'model'}
		<div class="cols">
			<p class="note title">{fill(L.columns, { n: algo.names.length })}</p>
			<ul class="names">
				{#each algo.names as n (n)}<li>{n}</li>{/each}
			</ul>
			<p class="note">{L.columnsNote}</p>
		</div>
		<div class="errbox">
			<p class="note title">{L.errTitle}</p>
			<Chart label={L.errChart} height={200} margin={{ top: 8, right: 16, bottom: 34, left: 48 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const fits = algoFits[interactionOnly]}
					{@const sx = scaleLinear().domain([1, MAX_DEGREE]).range([0, innerWidth])}
					{@const sy = scaleLinear().domain([0, 25]).range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} grid />
					<AxisX
						scale={sx}
						{innerHeight}
						label={L.degAxis}
						ticks={MAX_DEGREE}
						format={(v) => String(v)}
					/>
					<Line
						points={fits.map((f, d) => ({ x: d + 1, y: f.train }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-2)"
					/>
					<Line
						points={fits.map((f, d) => ({ x: d + 1, y: f.test }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-2)"
						dashed
					/>
					<line class="marker" x1={sx(degree)} x2={sx(degree)} y1={0} y2={innerHeight} />
					<circle class="pt2" cx={sx(degree)} cy={sy(fits[degree - 1].train)} r="5" />
					<circle class="ring2" cx={sx(degree)} cy={sy(fits[degree - 1].test)} r="5" />
				{/snippet}
			</Chart>
			<Legend items={errLegend} />
			<p class="note">{L.floor}</p>
		</div>
	{/if}
</div>

<PythonPanel
	code={python({
		temps: rows.map((r) => r.temp),
		weekends: rows.map((r) => r.weekend),
		rentals: y,
		trainSize: BIKE_TRAIN_SIZE,
		yours: yoursPowers,
		degree,
		interactionOnly: interactionOnly === 'on'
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
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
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
		gap: 0.6rem 1.5rem;
		align-items: center;
	}
	.inline {
		display: flex;
		align-items: center;
		gap: 0.5rem;
	}
	.chips {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.chip {
		font: inherit;
		font-family: ui-monospace, monospace;
		padding: 0.3rem 0.8rem;
		border-radius: 999px;
		border: 1px solid var(--border);
		background: var(--surface);
		color: var(--ink);
		cursor: pointer;
	}
	.chip[aria-pressed='true'] {
		background: var(--accent-fill);
		color: var(--accent-ink);
		border-color: transparent;
		font-weight: 600;
	}
	.chip:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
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
	.pt2 {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.ring2 {
		fill: var(--surface);
		stroke: var(--series-2);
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
	.names {
		display: flex;
		flex-wrap: wrap;
		gap: 0.35rem;
		list-style: none;
		margin: 0.4rem 0;
		padding: 0;
	}
	.names li {
		font-family: ui-monospace, monospace;
		font-size: 0.85rem;
		padding: 0.15rem 0.6rem;
		border-radius: 999px;
		background: var(--surface-2);
		color: var(--ink);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
