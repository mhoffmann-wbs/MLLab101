<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { flats, FLAT_DISTANCE_DOMAIN, FLAT_SIZE_DOMAIN } from '#lib/data/features.ts';
	import {
		gradientDescentRaw,
		knnRegressLoo,
		maxStableLearningRate,
		minMaxScale,
		scaleColumns
	} from '#lib/ml/features.ts';
	import { fitLinear, mseLinear, standardize, type LinearModel } from '#lib/ml/linear.ts';
	import { neighbors } from '#lib/ml/knn.ts';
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

	const K = 5;
	const GD_STEPS = 100;
	const LOG_MIN = -1;
	const LOG_MAX = 3;

	const text = {
		en: {
			s: 'Multiply the distance by s',
			unit: 'Distance measured in',
			unitKm: 'kilometres',
			unitM: 'metres',
			presetStd: 'StandardScaler',
			sizeAxis: 'Size (m²)',
			distAxis: 's × distance to the centre ({unit})',
			view: 'Axes',
			viewFill: 'Stretched to fit',
			viewEqual: 'To scale (1:1)',
			chart:
				'Scatter plot of 40 flats by size and by s times the distance to the centre, the two numbers the nearest-neighbour distance uses; dot size shows the rent. One flat is the query, its five nearest neighbours are linked and enclosed by the region that reaches the 5th neighbour.',
			flat: 'Flat: {size} m², {dist} {unit}, rent {rent} €. Click to make it the query.',
			legFlats: 'flats (size = rent)',
			legQuery: 'query flat',
			legNb: '5 nearest',
			hint: 'Click any flat to make it the query. The dashed line marks every point as far away as the 5th neighbour. Stretched to fit, both axes fill the box, so this line is an ellipse: tall and narrow when the distance counts little (size decides), wide and flat when it counts a lot (distance decides). To scale, one unit is equally long on both axes: the line is a circle, and the flats squeeze into a thin band along the feature that counts less.',
			queryTitle: 'Query flat',
			queryInfo: '{size} m², {dist} {unit} from the centre',
			predicted: 'Predicted rent (mean of the 5)',
			actual: 'Actual rent',
			off: 'off by {d} €',
			nbRents: 'Neighbour rents: {list} €',
			metric: 'Leave-one-out RMSE of 5-NN (€)',
			stdLabel: 'StandardScaler',
			dominates:
				'At s = {s}, a difference of 1 {unit} weighs as much as {s} m², so {who} decides almost alone.',
			whoSize: 'size',
			whoDist: 'distance',
			balanced: 'Both features have a say in the distance.',
			curveTitle: 'Error for every s',
			curve:
				'Line chart of the leave-one-out RMSE of 5-nearest-neighbour regression for every s on a log axis, with markers for your s, StandardScaler and MinMaxScaler.',
			sAxis: 's (m² per {unit}, log scale)',
			markYours: 'yours',
			markStd: 'StandardScaler',
			markMm: 'MinMaxScaler',
			curveNote:
				'StandardScaler divides each column by its standard deviation. That is the same as s = sd(size) / sd(distance) = {std}. MinMaxScaler divides by the range: s = {mm}. Switch the unit: their s changes, the scaled columns and the neighbours do not.',
			bestS: 'Lowest error on this grid: {rmse} € at s ≈ {s}.',
			gdTitle: 'Gradient descent on raw and on standardised features',
			gdIntro:
				'Linear regression rent ~ size + distance, both runs from all-zero weights, 100 steps, each at 95 % of the largest stable learning rate for its features: {raw} on raw features, {std} on standardised ones.',
			run: 'Run both descents',
			rerun: 'Run again',
			gdChart:
				'Line chart on a log scale of the mean squared error after each gradient-descent step, for raw and for standardised features.',
			stepAxis: 'step',
			mseAxis: 'MSE (€²)',
			legRaw: 'raw features',
			legStd: 'standardised',
			legOls: 'OLS',
			wTitle: 'Weights in original units after step {i}',
			colWeight: 'weight',
			colRaw: 'raw',
			colStd: 'standardised',
			colOls: 'OLS',
			rowSize: 'size (€ per m²)',
			rowDist: 'distance (€ per km)',
			rowInt: 'intercept (€)',
			rowMse: 'MSE',
			gdNote:
				'The size column has numbers up to 130, so it limits the learning rate. At that rate the distance weight and the intercept hardly move; the standardised run reaches the OLS solution.'
		},
		de: {
			s: 'Entfernung mal s',
			unit: 'Entfernung gemessen in',
			unitKm: 'Kilometern',
			unitM: 'Metern',
			presetStd: 'StandardScaler',
			sizeAxis: 'Fläche (m²)',
			distAxis: 's × Entfernung zum Zentrum ({unit})',
			view: 'Achsen',
			viewFill: 'Auf Fläche gestreckt',
			viewEqual: 'Maßstabsgetreu (1:1)',
			chart:
				'Streudiagramm von 40 Wohnungen nach Fläche und nach s mal der Entfernung zum Zentrum, den beiden Zahlen, mit denen der Nächste-Nachbarn-Abstand rechnet; die Punktgröße zeigt die Miete. Eine Wohnung ist die Anfrage, ihre fünf nächsten Nachbarn sind verbunden und von der Linie umschlossen, die bis zum 5. Nachbarn reicht.',
			flat: 'Wohnung: {size} m², {dist} {unit}, Miete {rent} €. Klick macht sie zur Anfrage.',
			legFlats: 'Wohnungen (Größe = Miete)',
			legQuery: 'Anfrage-Wohnung',
			legNb: '5 nächste',
			hint: 'Klick auf eine Wohnung, um sie zur Anfrage zu machen. Die gestrichelte Linie markiert alle Punkte, die so weit weg sind wie der 5. Nachbar. Auf die Fläche gestreckt füllen beide Achsen den Kasten, die Linie ist also eine Ellipse: hoch und schmal, wenn die Entfernung wenig zählt (die Fläche entscheidet), breit und flach, wenn sie viel zählt (die Entfernung entscheidet). Maßstabsgetreu ist eine Einheit auf beiden Achsen gleich lang: Die Linie ist ein Kreis, und die Wohnungen drängen sich in einem schmalen Streifen entlang des Merkmals, das weniger zählt.',
			queryTitle: 'Anfrage-Wohnung',
			queryInfo: '{size} m², {dist} {unit} vom Zentrum',
			predicted: 'Vorhergesagte Miete (Mittel der 5)',
			actual: 'Tatsächliche Miete',
			off: 'daneben um {d} €',
			nbRents: 'Mieten der Nachbarn: {list} €',
			metric: 'Leave-one-out-RMSE von 5-NN (€)',
			stdLabel: 'StandardScaler',
			dominates:
				'Bei s = {s} wiegt ein Unterschied von 1 {unit} so viel wie {s} m², also entscheidet fast allein {who}.',
			whoSize: 'die Fläche',
			whoDist: 'die Entfernung',
			balanced: 'Beide Merkmale haben im Abstand ein Wort mitzureden.',
			curveTitle: 'Fehler für jedes s',
			curve:
				'Liniendiagramm der Leave-one-out-RMSE der 5-Nächste-Nachbarn-Regression für jedes s auf einer logarithmischen Achse, mit Markierungen für dein s, den StandardScaler und den MinMaxScaler.',
			sAxis: 's (m² pro {unit}, log. Skala)',
			markYours: 'deins',
			markStd: 'StandardScaler',
			markMm: 'MinMaxScaler',
			curveNote:
				'Der StandardScaler teilt jede Spalte durch ihre Standardabweichung. Das ist dasselbe wie s = sd(Fläche) / sd(Entfernung) = {std}. Der MinMaxScaler teilt durch die Spannweite: s = {mm}. Wechsle die Einheit: Ihr s ändert sich, die skalierten Spalten und die Nachbarn nicht.',
			bestS: 'Kleinster Fehler auf diesem Raster: {rmse} € bei s ≈ {s}.',
			gdTitle: 'Gradientenabstieg mit rohen und standardisierten Merkmalen',
			gdIntro:
				'Lineare Regression Miete ~ Fläche + Entfernung, beide Läufe ab Gewichten 0, 100 Schritte, jeweils mit 95 % der größten stabilen Lernrate für ihre Merkmale: {raw} bei rohen, {std} bei standardisierten Merkmalen.',
			run: 'Beide Abstiege starten',
			rerun: 'Nochmal starten',
			gdChart:
				'Liniendiagramm auf logarithmischer Skala des mittleren quadratischen Fehlers nach jedem Schritt des Gradientenabstiegs, für rohe und für standardisierte Merkmale.',
			stepAxis: 'Schritt',
			mseAxis: 'MSE (€²)',
			legRaw: 'rohe Merkmale',
			legStd: 'standardisiert',
			legOls: 'OLS',
			wTitle: 'Gewichte in Originaleinheiten nach Schritt {i}',
			colWeight: 'Gewicht',
			colRaw: 'roh',
			colStd: 'standardisiert',
			colOls: 'OLS',
			rowSize: 'Fläche (€ pro m²)',
			rowDist: 'Entfernung (€ pro km)',
			rowInt: 'Achsenabschnitt (€)',
			rowMse: 'MSE',
			gdNote:
				'Die Flächenspalte hat Werte bis 130 und begrenzt damit die Lernrate. Bei dieser Rate bewegen sich das Entfernungsgewicht und der Achsenabschnitt kaum; der standardisierte Lauf erreicht die OLS-Lösung.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const data = flats();
	const X = data.map((f) => [f.size, f.distance]);
	const y = data.map((f) => f.rent);
	const rentLo = Math.min(...y);
	const rentHi = Math.max(...y);

	// Scalers as the multiplier s of the distance column (relative to the size column)
	const std = standardize(X);
	const sStd = std.sd[0] / std.sd[1];
	const colRange = (j: number) => Math.max(...X.map((r) => r[j])) - Math.min(...X.map((r) => r[j]));
	const sMm = colRange(0) / colRange(1);
	const stdRmse = knnRegressLoo(std.Z, y, K).rmse;
	const mmRmse = knnRegressLoo(minMaxScale(X).Z, y, K).rmse;

	/** LOO RMSE over a log grid of s, computed once. */
	const GRID = Array.from(
		{ length: 61 },
		(_, i) => 10 ** (LOG_MIN + (i * (LOG_MAX - LOG_MIN)) / 60)
	);
	const curve = GRID.map((s) => ({ x: s, y: knnRegressLoo(scaleColumns(X, [1, s]), y, K).rmse }));
	const bestPoint = curve.reduce((b, p) => (p.y < b.y ? p : b));

	// Gradient descent: raw vs standardised, from all-zero weights
	const zero: LinearModel = { weights: [0, 0], intercept: 0 };
	const lrRaw = 0.95 * maxStableLearningRate(X);
	const lrStd = 0.95 * maxStableLearningRate(std.Z);
	const rawPath = gradientDescentRaw(X, y, zero, { learningRate: lrRaw, steps: GD_STEPS });
	const stdPath = gradientDescentRaw(std.Z, y, zero, { learningRate: lrStd, steps: GD_STEPS });
	/** Weights of the standardised model in the original units. */
	const toOriginal = (m: LinearModel): LinearModel => {
		const weights = m.weights.map((b, j) => b / std.sd[j]);
		return {
			weights,
			intercept: m.intercept - weights.reduce((s, w, j) => s + w * std.mean[j], 0)
		};
	};
	const rawMse = rawPath.map((m) => mseLinear(m, X, y));
	const stdMse = stdPath.map((m) => mseLinear(m, std.Z, y));
	const ols = fitLinear(X, y);
	const olsMse = mseLinear(ols, X, y);

	// The default query: the flat nearest to the middle of the plot
	const mid = [
		(FLAT_SIZE_DOMAIN[0] + FLAT_SIZE_DOMAIN[1]) / 2,
		(FLAT_DISTANCE_DOMAIN[0] + FLAT_DISTANCE_DOMAIN[1]) / 2
	];
	const startQuery = X.map((r, i) => ({
		i,
		d: Math.hypot((r[0] - mid[0]) / 100, (r[1] - mid[1]) / 15)
	})).reduce((b, c) => (c.d < b.d ? c : b)).i;

	let mode = $state<'manual' | 'model'>('manual');
	let logS = $state(0);
	let query = $state(startQuery);
	let ran = $state(false);
	let view = $state<'fill' | 'equal'>('fill');
	let unit = $state<'km' | 'm'>('km');
	const stepper = new Stepper({ interval: 60 });
	$effect(() => () => stepper.pause());

	/** Metres per unit of the distance column as shown: 1 for km, 1000 for m. */
	const u = $derived(unit === 'km' ? 1 : 1000);
	const logMin = $derived(LOG_MIN - Math.log10(u));
	const logMax = $derived(LOG_MAX - Math.log10(u));
	/** Your multiplier of the distance column in its current unit. */
	const s = $derived(10 ** logS);
	/** The multiplier relative to km, which all the maths uses. */
	const sKm = $derived(s * u);
	const scaled = $derived(scaleColumns(X, [1, sKm]));
	const yourRmse = $derived(knnRegressLoo(scaled, y, K).rmse);
	const nbs = $derived(neighbors(scaled, scaled[query], K, query));
	const nbSet = $derived(new Set(nbs.map((b) => b.index)));
	const radius = $derived(nbs[nbs.length - 1].distance);
	const predicted = $derived(nbs.reduce((a, b) => a + y[b.index], 0) / K);
	const step = $derived(ran ? stepper.index : 0);

	function setS(v: number) {
		logS = Math.min(logMax, Math.max(logMin, Math.log10(v)));
	}
	/** A new unit changes the numbers in the distance column; s starts again at 1 (the raw column). */
	function setUnit(v: 'km' | 'm') {
		unit = v;
		logS = 0;
	}
	function run() {
		ran = true;
		stepper.load(GD_STEPS + 1);
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		ran = false;
		logS = 0;
		query = startQuery;
		view = 'fill';
		unit = 'km';
	}

	const fmtS = (v: number) =>
		v >= 100
			? fmt(lang, v, 0)
			: v >= 10
				? fmt(lang, v, 1)
				: v >= 1
					? fmt(lang, v, 2)
					: fmt(lang, v, 1 - Math.floor(Math.log10(v)));
	/** A distance in km, shown in the current unit. */
	const fmtDist = (km: number) => fmt(lang, km * u, unit === 'km' ? 1 : 0);
	const unitSym = $derived(unit === 'km' ? 'km' : 'm');
	const fmtEur = (v: number) => fmt(lang, v, 0);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const SUP: Record<string, string> = {
		'-': '⁻',
		'0': '⁰',
		'1': '¹',
		'2': '²',
		'3': '³',
		'4': '⁴',
		'5': '⁵',
		'6': '⁶',
		'7': '⁷',
		'8': '⁸',
		'9': '⁹'
	};
	const fmtSci = (v: number) => {
		const [m, e] = v.toExponential(1).split('e');
		return `${fmt(lang, Number(m), 1)} × 10${[...String(Number(e))].map((c) => SUP[c] ?? c).join('')}`;
	};
	const fmtW = (v: number) => fmt(lang, v, 2);

	// Which feature decides? Size spans ~100 m², distance·s spans ~14.5·s: the larger span dominates.
	const sizeSpan = 100;
	const distSpan = $derived(14.5 * sKm);
	const decides = $derived(
		distSpan > 3 * sizeSpan ? 'distance' : distSpan < sizeSpan / 3 ? 'size' : 'both'
	);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 280), 420)));
	const uid = $props.id();

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const viewOptions = $derived([
		{ value: 'fill' as const, label: L.viewFill },
		{ value: 'equal' as const, label: L.viewEqual }
	]);
	/**
	 * Plot domains in the units the distance uses: size in m², s × distance.
	 * Stretched: each axis spans its data. To scale: one unit has the same length in px on both
	 * axes, so the axis with room to spare is widened around its centre.
	 */
	function domains(w: number, h: number): { x: [number, number]; y: [number, number] } {
		const xd = FLAT_SIZE_DOMAIN;
		const yd: [number, number] = [FLAT_DISTANCE_DOMAIN[0] * sKm, FLAT_DISTANCE_DOMAIN[1] * sKm];
		if (view === 'fill' || w <= 0 || h <= 0) return { x: xd, y: yd };
		const k = Math.min(w / (xd[1] - xd[0]), h / (yd[1] - yd[0]));
		const around = (d: [number, number], span: number): [number, number] => {
			const c = (d[0] + d[1]) / 2;
			return [c - span / 2, c + span / 2];
		};
		return { x: around(xd, w / k), y: around(yd, h / k) };
	}
	const unitOptions = $derived([
		{ value: 'km' as const, label: L.unitKm },
		{ value: 'm' as const, label: L.unitM }
	]);
	const legendItems = $derived([
		{ label: L.legFlats, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legQuery, color: 'var(--ink)', kind: 'dot' as const },
		{ label: L.legNb, color: 'var(--ink-2)' }
	]);
	const gdLegend = $derived([
		{ label: L.legRaw, color: 'var(--series-1)' },
		{ label: L.legStd, color: 'var(--series-2)' }
	]);
	const radiusOf = (r: number) => 3.5 + (4 * (r - rentLo)) / (rentHi - rentLo);
	const rawW = $derived(rawPath[step]);
	const stdW = $derived(toOriginal(stdPath[step]));
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	<div class="controls">
		<div class="field">
			<span class="label">{L.unit}</span>
			<SegmentedControl label={L.unit} options={unitOptions} bind:value={() => unit, setUnit} />
		</div>
		<Slider
			label={L.s}
			bind:value={logS}
			min={logMin}
			max={logMax}
			step={0.01}
			format={(v) => fmtS(10 ** v)}
		/>
		<div class="buttons">
			{#if mode === 'model'}<Button onclick={() => setS(sStd / u)}>{L.presetStd}</Button>{/if}
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<div class="field view">
				<span class="label">{L.view}</span>
				<SegmentedControl label={L.view} options={viewOptions} bind:value={view} />
			</div>
			<Chart
				label={L.chart}
				height={chartHeight}
				margin={{ top: 12, right: 16, bottom: 44, left: 72 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const dom = domains(innerWidth, innerHeight)}
					{@const x = scaleLinear().domain(dom.x).range([0, innerWidth])}
					{@const yS = scaleLinear().domain(dom.y).range([innerHeight, 0])}
					<clipPath id="{uid}-clip">
						<rect width={innerWidth} height={innerHeight} />
					</clipPath>
					<AxisY
						scale={yS}
						{innerWidth}
						label={fill(L.distAxis, { unit: unitSym })}
						labelOffset={58}
						grid
						format={fmtNum}
					/>
					<AxisX scale={x} {innerHeight} label={L.sizeAxis} ticks={6} format={fmtNum} />
					<g clip-path="url(#{uid}-clip)">
						<ellipse
							class="reach"
							cx={x(X[query][0])}
							cy={yS(scaled[query][1])}
							rx={Math.abs(x(radius) - x(0))}
							ry={Math.abs(yS(radius) - yS(0))}
						/>
					</g>
					{#each nbs as b (b.index)}
						<line
							class="link"
							x1={x(X[query][0])}
							y1={yS(scaled[query][1])}
							x2={x(X[b.index][0])}
							y2={yS(scaled[b.index][1])}
						/>
					{/each}
					{#each data as f, i (i)}
						<g
							class="flat"
							role="button"
							tabindex="0"
							aria-label={fill(L.flat, {
								size: f.size,
								dist: fmtDist(f.distance),
								unit: unitSym,
								rent: f.rent
							})}
							aria-pressed={i === query}
							onclick={() => (query = i)}
							onkeydown={(e) => {
								if (e.key === 'Enter' || e.key === ' ') {
									e.preventDefault();
									query = i;
								}
							}}
						>
							<circle class="hit" cx={x(f.size)} cy={yS(scaled[i][1])} r="11" />
							<circle
								class="pt"
								class:nb={nbSet.has(i)}
								class:q={i === query}
								cx={x(f.size)}
								cy={yS(scaled[i][1])}
								r={i === query ? Math.max(7, radiusOf(f.rent)) : radiusOf(f.rent)}
							/>
						</g>
					{/each}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
			<p class="hint">{L.hint}</p>
		</div>

		<div class="readout">
			<div class="stat">
				<p class="label">{L.queryTitle}</p>
				<p class="eq">
					{fill(L.queryInfo, { size: X[query][0], dist: fmtDist(X[query][1]), unit: unitSym })}
				</p>
				<p class="note tabular">
					{L.predicted}: <strong>{fmtEur(predicted)} €</strong><br />
					{L.actual}: <strong>{fmtEur(y[query])} €</strong>
					({fill(L.off, { d: fmtEur(Math.abs(predicted - y[query])) })})
				</p>
				<p class="note tabular">
					{fill(L.nbRents, { list: nbs.map((b) => fmtEur(y[b.index])).join(', ') })}
				</p>
				<p class="note">
					{#if decides === 'both'}{L.balanced}{:else}{fill(L.dominates, {
							s: fmtS(s),
							unit: unitSym,
							who: decides === 'size' ? L.whoSize : L.whoDist
						})}{/if}
				</p>
			</div>
			<Scoreboard
				metric={L.metric}
				yours={yourRmse}
				best={stdRmse}
				bestLabel={L.stdLabel}
				format={fmtEur}
				tolerance={0.02}
			/>
			{#if mode === 'model'}
				<div>
					<p class="label">{L.curveTitle}</p>
					<Chart label={L.curve} height={200} margin={{ top: 16, right: 12, bottom: 40, left: 44 }}>
						{#snippet children({ innerWidth, innerHeight })}
							{@const sx = scaleLog()
								.domain([10 ** LOG_MIN / u, 10 ** LOG_MAX / u])
								.range([0, innerWidth])}
							{@const lo = Math.floor(Math.min(...curve.map((p) => p.y)) / 20) * 20 - 20}
							{@const hi = Math.ceil(Math.max(...curve.map((p) => p.y)) / 20) * 20 + 10}
							{@const sy = scaleLinear().domain([lo, hi]).range([innerHeight, 0])}
							<AxisY scale={sy} {innerWidth} ticks={4} grid format={fmtNum} />
							<AxisX
								scale={sx}
								{innerHeight}
								tickValues={[0.1, 1, 10, 100, 1000].map((v) => v / u)}
								label={fill(L.sAxis, { unit: unitSym })}
								format={(v) => v.toLocaleString(lang, { maximumSignificantDigits: 3 })}
							/>
							<Line
								points={curve.map((p) => ({ x: p.x / u, y: p.y }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-1)"
							/>
							<line class="mk mm" x1={sx(sMm / u)} x2={sx(sMm / u)} y1="0" y2={innerHeight} />
							<line class="mk std" x1={sx(sStd / u)} x2={sx(sStd / u)} y1="0" y2={innerHeight} />
							<line class="mk you" x1={sx(s)} x2={sx(s)} y1="0" y2={innerHeight} />
							<circle class="dot mm" cx={sx(sMm / u)} cy={sy(mmRmse)} r="4.5" />
							<circle class="dot std" cx={sx(sStd / u)} cy={sy(stdRmse)} r="4.5" />
							<circle class="dot you" cx={sx(s)} cy={sy(yourRmse)} r="5" />
						{/snippet}
					</Chart>
					<Legend
						items={[
							{ label: `${L.markYours} (${fmtS(s)})`, color: 'var(--series-3)', kind: 'dot' },
							{ label: `${L.markStd} (${fmtS(sStd / u)})`, color: 'var(--series-2)', kind: 'dot' },
							{ label: `${L.markMm} (${fmtS(sMm / u)})`, color: 'var(--ink-2)', kind: 'dot' }
						]}
					/>
					<p class="note">{fill(L.curveNote, { std: fmtS(sStd / u), mm: fmtS(sMm / u) })}</p>
					<p class="note">
						{fill(L.bestS, { rmse: fmtEur(bestPoint.y), s: fmtS(bestPoint.x / u) })}
					</p>
				</div>
			{/if}
		</div>
	</div>

	{#if mode === 'model'}
		<div class="gd">
			<h3>{L.gdTitle}</h3>
			<p class="note">{fill(L.gdIntro, { raw: fmtSci(lrRaw), std: fmt(lang, lrStd, 2) })}</p>
			<div class="buttons">
				<Button variant="primary" onclick={run}>{ran ? L.rerun : L.run}</Button>
			</div>
			<PlayControls {stepper} />
			<div class="gdgrid">
				<div class="plot">
					<Chart
						label={L.gdChart}
						height={230}
						margin={{ top: 10, right: 12, bottom: 40, left: 64 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const sx = scaleLinear().domain([0, GD_STEPS]).range([0, innerWidth])}
							{@const hi = Math.max(rawMse[0], stdMse[0])}
							{@const sy = scaleLog()
								.domain([olsMse * 0.8, hi])
								.range([innerHeight, 0])
								.clamp(true)}
							<AxisY
								scale={sy}
								{innerWidth}
								tickValues={[1e4, 1e5, 1e6].filter((v) => v > olsMse * 0.8 && v < hi)}
								grid
								label={L.mseAxis}
								format={fmtNum}
							/>
							<AxisX scale={sx} {innerHeight} ticks={5} label={L.stepAxis} />
							<Line
								points={[
									{ x: 0, y: olsMse },
									{ x: GD_STEPS, y: olsMse }
								]}
								xScale={sx}
								yScale={sy}
								color="var(--ink-2)"
								dashed
								width={1.5}
							/>
							<Line
								points={rawMse.slice(0, step + 1).map((v, i) => ({ x: i, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-1)"
								width={2.5}
							/>
							<Line
								points={stdMse.slice(0, step + 1).map((v, i) => ({ x: i, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
								width={2.5}
							/>
						{/snippet}
					</Chart>
					<Legend items={[...gdLegend, { label: L.legOls, color: 'var(--ink-2)', dashed: true }]} />
				</div>
				<div class="wtable">
					<p class="label">{fill(L.wTitle, { i: step })}</p>
					<table class="tabular">
						<thead>
							<tr>
								<th scope="col"><span class="sr">{L.colWeight}</span></th>
								<th scope="col">{L.colRaw}</th>
								<th scope="col">{L.colStd}</th>
								<th scope="col">{L.colOls}</th>
							</tr>
						</thead>
						<tbody>
							<tr>
								<th scope="row">{L.rowSize}</th>
								<td>{fmtW(rawW.weights[0])}</td>
								<td>{fmtW(stdW.weights[0])}</td>
								<td>{fmtW(ols.weights[0])}</td>
							</tr>
							<tr>
								<th scope="row">{L.rowDist}</th>
								<td>{fmtW(rawW.weights[1])}</td>
								<td>{fmtW(stdW.weights[1])}</td>
								<td>{fmtW(ols.weights[1])}</td>
							</tr>
							<tr>
								<th scope="row">{L.rowInt}</th>
								<td>{fmtW(rawW.intercept)}</td>
								<td>{fmtW(stdW.intercept)}</td>
								<td>{fmtW(ols.intercept)}</td>
							</tr>
							<tr>
								<th scope="row">{L.rowMse}</th>
								<td>{fmtEur(rawMse[step])}</td>
								<td>{fmtEur(stdMse[step])}</td>
								<td>{fmtEur(olsMse)}</td>
							</tr>
						</tbody>
					</table>
					<p class="note">{L.gdNote}</p>
				</div>
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={python({
		size: data.map((f) => f.size),
		distance: data.map((f) => (unit === 'km' ? f.distance : Math.round(f.distance * 1000))),
		unit,
		rent: y,
		s: Number(s.toPrecision(3)),
		query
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
		margin: 0;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.4fr) minmax(240px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.view {
		margin-bottom: 0.4rem;
	}
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.flat {
		cursor: pointer;
		outline: none;
	}
	.hit {
		fill: transparent;
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.pt.nb {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.pt.q {
		fill: var(--ink);
		stroke: var(--surface);
		stroke-width: 2;
	}
	.flat:focus-visible .pt {
		stroke: var(--accent);
		stroke-width: 3;
	}
	.reach {
		fill: color-mix(in srgb, var(--ink) 6%, transparent);
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 5 4;
	}
	.link {
		stroke: var(--ink-2);
		stroke-width: 1.2;
	}
	.mk {
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
	}
	.mk.you,
	.dot.you {
		stroke: var(--series-3);
		fill: var(--series-3);
	}
	.mk.std,
	.dot.std {
		stroke: var(--series-2);
		fill: var(--series-2);
	}
	.mk.mm,
	.dot.mm {
		stroke: var(--ink-2);
		fill: var(--ink-2);
	}
	.dot {
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.75rem;
	}
	.eq {
		font-weight: 700;
		margin: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0.2rem 0 0;
	}
	.gd {
		display: grid;
		gap: 0.6rem;
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
	}
	.gd h3 {
		margin: 0;
		font-size: 1.05rem;
	}
	.gdgrid {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
		gap: 1rem 1.5rem;
		align-items: start;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	th,
	td {
		padding: 0.25rem 0.4rem;
		text-align: right;
		border-bottom: 1px solid var(--border);
	}
	th[scope='row'] {
		text-align: left;
		font-weight: 500;
		color: var(--ink-2);
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	.sr {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
