<!--
	Cyclical encoding of the hour of day. You: drag one weight arrow on a clock face (direction =
	warmest hour, length = swing) and set the level; the prediction for an hour is its projection
	onto the arrow. Algorithm: least squares on raw hour, one-hot hours or sin & cos, scored by the
	RMSE on two test days.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitLinear, mseLinear, predictRow, type LinearModel } from '#lib/ml/linear.ts';
	import { cyclicalEncode, oneHot } from '#lib/ml/features.ts';
	import { hourlyTemps } from '#lib/data/features.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonCyclical } from './python.ts';

	type Enc = 'raw' | 'onehot' | 'sincos';
	const START = { level: 14, arrow: { x: 0, y: 3 } };
	/** Clock face: weights in °C on both axes; the hour ring is drawn at radius RING. */
	const CLOCK = 8;
	const RING = 6.5;
	const TEMP_DOMAIN: [number, number] = [4, 24];

	const text = {
		en: {
			level: 'Level b (°C)',
			enc: 'Encode the hour as',
			encRaw: 'raw hour',
			encOneHot: 'one-hot',
			encSinCos: 'sin & cos',
			clockTitle: 'Each hour as a point on a circle, and your weight arrow',
			clock:
				'Clock face with the 24 hours as points on a circle, midnight at the top and 6:00 on the right; filled points are hours with training readings. An arrow from the centre shows the two weights of sin and cos: it points to the warmest hour, and its length is the swing in °C.',
			arrow: 'Tip of the weight arrow: sin weight {x}, cos weight {y}',
			hollow: 'Hollow points: hours without a training reading.',
			hint: 'Drag the tip of the arrow. It points to the warmest hour; its length is the swing above and below the level.',
			yourArrow: 'Your arrow: warmest at {h}, ±{a} °C around {b} °C.',
			algoArrow: 'Least squares: warmest at {h}, ±{a} °C around {b} °C.',
			lineTitle: 'Two days in a row, with the predictions',
			line: 'Temperature over two days in a row: training readings as filled dots (repeated on both days), test readings as rings, your model and the algorithm’s model as lines.',
			timeAxis: 'Hour of day',
			tempAxis: 'Temperature (°C)',
			midnight: 'midnight',
			legTrain: 'training readings (36)',
			legTest: 'test days (48)',
			legYours: 'your model',
			legAlgo: 'algorithm: {enc}',
			metric: 'RMSE on the test days (°C)',
			best: 'Least squares, sin & cos',
			tableTitle: 'Least squares with each encoding',
			colEnc: 'encoding',
			colCols: 'columns',
			colTrain: 'train RMSE',
			colTest: 'test RMSE',
			rowYours: 'your arrow',
			wrap: 'Hour 23 and hour 0 are one hour apart. As raw numbers they differ by 23; on the circle they are {d} apart, as close as any two neighbouring hours.',
			noteRaw:
				'A raw hour gets a single weight: the line climbs from {a} °C at 0:00 to {b} °C at 23:00 and jumps back at midnight. It can neither bend nor close the circle.',
			noteOneHot:
				'One-hot learns each hour on its own. The {n} hours without a training reading ({list}) all get the intercept, {c} °C, whatever their neighbours say.',
			noteSinCos:
				'Two columns describe the whole circle. The fit shares information between neighbouring hours, so hours without a training reading are no problem.'
		},
		de: {
			level: 'Niveau b (°C)',
			enc: 'Stunde kodieren als',
			encRaw: 'rohe Stunde',
			encOneHot: 'One-hot',
			encSinCos: 'sin & cos',
			clockTitle: 'Jede Stunde als Punkt auf einem Kreis, und dein Gewichtspfeil',
			clock:
				'Zifferblatt mit den 24 Stunden als Punkte auf einem Kreis, Mitternacht oben und 6 Uhr rechts; ausgefüllte Punkte sind Stunden mit Trainingsmessungen. Ein Pfeil vom Mittelpunkt zeigt die beiden Gewichte von sin und cos: Er zeigt auf die wärmste Stunde, seine Länge ist der Ausschlag in °C.',
			arrow: 'Spitze des Gewichtspfeils: sin-Gewicht {x}, cos-Gewicht {y}',
			hollow: 'Hohle Punkte: Stunden ohne Trainingsmessung.',
			hint: 'Zieh die Spitze des Pfeils. Er zeigt auf die wärmste Stunde; seine Länge ist der Ausschlag über und unter dem Niveau.',
			yourArrow: 'Dein Pfeil: am wärmsten um {h}, ±{a} °C um {b} °C.',
			algoArrow: 'Kleinste Quadrate: am wärmsten um {h}, ±{a} °C um {b} °C.',
			lineTitle: 'Zwei Tage hintereinander, mit den Vorhersagen',
			line: 'Temperatur über zwei aufeinanderfolgende Tage: Trainingsmessungen als ausgefüllte Punkte (an beiden Tagen wiederholt), Testmessungen als Ringe, dein Modell und das Modell des Algorithmus als Linien.',
			timeAxis: 'Uhrzeit (Stunde)',
			tempAxis: 'Temperatur (°C)',
			midnight: 'Mitternacht',
			legTrain: 'Trainingsmessungen (36)',
			legTest: 'Testtage (48)',
			legYours: 'dein Modell',
			legAlgo: 'Algorithmus: {enc}',
			metric: 'RMSE an den Testtagen (°C)',
			best: 'Kleinste Quadrate, sin & cos',
			tableTitle: 'Kleinste Quadrate mit jeder Kodierung',
			colEnc: 'Kodierung',
			colCols: 'Spalten',
			colTrain: 'Train-RMSE',
			colTest: 'Test-RMSE',
			rowYours: 'dein Pfeil',
			wrap: 'Stunde 23 und Stunde 0 liegen eine Stunde auseinander. Als rohe Zahlen unterscheiden sie sich um 23; auf dem Kreis liegen sie {d} auseinander, so nah wie zwei beliebige benachbarte Stunden.',
			noteRaw:
				'Eine rohe Stunde bekommt ein einziges Gewicht: Die Gerade steigt von {a} °C um 0 Uhr auf {b} °C um 23 Uhr und springt um Mitternacht zurück. Sie kann sich weder biegen noch den Kreis schließen.',
			noteOneHot:
				'One-hot lernt jede Stunde für sich. Die {n} Stunden ohne Trainingsmessung ({list}) bekommen alle den Achsenabschnitt, {c} °C, egal was ihre Nachbarn sagen.',
			noteSinCos:
				'Zwei Spalten beschreiben den ganzen Kreis. Die Anpassung teilt Information zwischen benachbarten Stunden, darum sind Stunden ohne Trainingsmessung kein Problem.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	const { train, test } = hourlyTemps();
	const y = train.map((r) => r.temp);
	const yt = test.map((r) => r.temp);
	const HOURS = Array.from({ length: 24 }, (_, h) => String(h));
	const encode: Record<Enc, (hours: number[]) => number[][]> = {
		raw: (hs) => hs.map((h) => [h]),
		onehot: (hs) => oneHot(hs.map(String), HOURS).Z,
		sincos: (hs) => cyclicalEncode(hs, 24)
	};
	const COLUMNS: Record<Enc, number> = { raw: 1, onehot: 24, sincos: 2 };
	const rmse = (m: LinearModel, enc: Enc, rows: typeof train, ys: number[]) =>
		Math.sqrt(mseLinear(m, encode[enc](rows.map((r) => r.hour)), ys));
	const fits = (['raw', 'onehot', 'sincos'] as const).map((enc) => {
		const model = fitLinear(encode[enc](train.map((r) => r.hour)), y);
		return { enc, model, train: rmse(model, enc, train, y), test: rmse(model, enc, test, yt) };
	});
	const fitOf = (enc: Enc) => fits.find((f) => f.enc === enc)!;
	const seen = new Set(train.map((r) => r.hour));
	const missing = Array.from({ length: 24 }, (_, h) => h).filter((h) => !seen.has(h));

	let mode = $state<'manual' | 'model'>('manual');
	let enc = $state<Enc>('sincos');
	let level = $state(START.level);
	let arrow = $state<Point>({ ...START.arrow });

	/** Your model: level + w_sin·sin + w_cos·cos, as a linear model on the sin/cos columns. */
	const yours = $derived<LinearModel>({ intercept: level, weights: [arrow.x, arrow.y] });
	const yourTrain = $derived(rmse(yours, 'sincos', train, y));
	const yourTest = $derived(rmse(yours, 'sincos', test, yt));
	const algo = $derived(fitOf(enc));
	const best = fitOf('sincos');

	/** Prediction at a (possibly fractional) time of day for an encoding. */
	function predictAt(m: LinearModel, e: Enc, time: number): number {
		const h = time % 24;
		if (e === 'raw') return predictRow(m, [h]);
		if (e === 'onehot') return predictRow(m, encode.onehot([Math.floor(h)])[0]);
		return predictRow(m, cyclicalEncode([h], 24)[0]);
	}
	const TIMES = Array.from({ length: 48 * 20 }, (_, i) => i / 20);
	function curvePath(
		m: LinearModel,
		e: Enc,
		x: (v: number) => number,
		yS: (v: number) => number
	): string {
		return TIMES.map(
			(tm, i) => `${i ? 'L' : 'M'}${x(tm).toFixed(1)},${yS(predictAt(m, e, tm)).toFixed(1)}`
		).join('');
	}

	/** Warmest hour (h:mm) and swing of a sin/cos weight pair. */
	function describeArrow(ws: number, wc: number) {
		const angle = (Math.atan2(ws, wc) + 2 * Math.PI) % (2 * Math.PI);
		const minutes = Math.round((angle / (2 * Math.PI)) * 24 * 60) % (24 * 60);
		const hh = Math.floor(minutes / 60);
		const mm = String(minutes % 60).padStart(2, '0');
		return { h: `${hh}:${mm}`, a: fmt(lang, Math.hypot(ws, wc), 1) };
	}

	const handles = $derived(mode === 'manual' ? [arrow] : []);
	function setHandles(next: Point[]) {
		if (next.length) arrow = { x: Number(next[0].x.toFixed(2)), y: Number(next[0].y.toFixed(2)) };
	}
	function reset() {
		level = START.level;
		arrow = { ...START.arrow };
		enc = 'sincos';
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const encLabel = $derived<Record<Enc, string>>({
		raw: L.encRaw,
		onehot: L.encOneHot,
		sincos: L.encSinCos
	});
	const encOptions = $derived(
		(['raw', 'onehot', 'sincos'] as const).map((value) => ({ value, label: encLabel[value] }))
	);
	const ringDist = 2 * Math.sin(Math.PI / 24);
	const f2 = (v: number) => fmt(lang, v, 2);
	const f1 = (v: number) => fmt(lang, v, 1);
	const rawModel = fitOf('raw').model;
	const algoNote = $derived(
		enc === 'raw'
			? fill(L.noteRaw, { a: f1(predictRow(rawModel, [0])), b: f1(predictRow(rawModel, [23])) })
			: enc === 'onehot'
				? fill(L.noteOneHot, {
						n: missing.length,
						list: missing.map((h) => `${h}:00`).join(', '),
						c: f1(fitOf('onehot').model.intercept)
					})
				: L.noteSinCos
	);

	let clockWidth = $state(0);
	const clockSize = $derived(Math.round(Math.min(Math.max(clockWidth, 220), 320)));
	const yourInfo = $derived(describeArrow(arrow.x, arrow.y));
	const bestInfo = describeArrow(best.model.weights[0], best.model.weights[1]);
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if mode === 'manual'}
			<Slider label={L.level} bind:value={level} min={6} max={22} step={0.1} format={f1} />
		{:else}
			<div class="field">
				<span class="label">{L.enc}</span>
				<SegmentedControl label={L.enc} options={encOptions} bind:value={enc} />
			</div>
		{/if}
	</div>
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="charts">
		<div class="clock" bind:clientWidth={clockWidth}>
			<p class="subhead">{L.clockTitle}</p>
			<Chart
				label={L.clock}
				height={clockSize}
				margin={{ top: 10, right: 10, bottom: 10, left: 10 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const side = Math.min(innerWidth, innerHeight)}
					{@const x = scaleLinear()
						.domain([-CLOCK, CLOCK])
						.range([(innerWidth - side) / 2, (innerWidth + side) / 2])}
					{@const yS = scaleLinear()
						.domain([-CLOCK, CLOCK])
						.range([(innerHeight + side) / 2, (innerHeight - side) / 2])}
					{@const r = x(RING) - x(0)}
					<circle class="ring" cx={x(0)} cy={yS(0)} {r} />
					{#each cyclicalEncode( Array.from({ length: 24 }, (_, h) => h), 24 ) as [s, c], h (h)}
						<circle
							class="hour"
							class:empty={!seen.has(h)}
							cx={x(RING * s)}
							cy={yS(RING * c)}
							r="4"
						/>
						{#if h % 3 === 0}
							<text
								class="hlab"
								x={x((RING + 1.1) * s)}
								y={yS((RING + 1.1) * c)}
								text-anchor="middle"
								dominant-baseline="middle">{h}</text
							>
						{/if}
					{/each}
					{#if mode === 'model' && enc === 'sincos'}
						<line
							class="arrow algo"
							x1={x(0)}
							y1={yS(0)}
							x2={x(best.model.weights[0])}
							y2={yS(best.model.weights[1])}
						/>
						<circle
							class="tip algo"
							cx={x(best.model.weights[0])}
							cy={yS(best.model.weights[1])}
							r="6"
						/>
					{/if}
					<line class="arrow you" x1={x(0)} y1={yS(0)} x2={x(arrow.x)} y2={yS(arrow.y)} />
					{#if mode === 'manual'}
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
							describe={(p) => fill(L.arrow, { x: f2(p.x), y: f2(p.y) })}
						/>
					{:else}
						<circle class="tip you" cx={x(arrow.x)} cy={yS(arrow.y)} r="6" />
					{/if}
				{/snippet}
			</Chart>
			<p class="note">
				{fill(L.yourArrow, { ...yourInfo, b: f1(level) })}
				{#if mode === 'model' && enc === 'sincos'}
					{fill(L.algoArrow, { ...bestInfo, b: f1(best.model.intercept) })}
				{/if}
			</p>
			<p class="note">{L.hollow}</p>
			{#if mode === 'manual'}<p class="note">{L.hint}</p>{/if}
		</div>

		<div class="plot">
			<p class="subhead">{L.lineTitle}</p>
			<Chart label={L.line} height={300} margin={{ top: 14, right: 12, bottom: 44, left: 48 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([0, 48]).range([0, innerWidth])}
					{@const yS = scaleLinear().domain(TEMP_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={yS} {innerWidth} label={L.tempAxis} grid ticks={5} format={f1} />
					<AxisX
						scale={x}
						{innerHeight}
						label={L.timeAxis}
						tickValues={[0, 6, 12, 18, 24, 30, 36, 42, 48]}
						format={(v) => String(v % 24)}
					/>
					<line class="mid" x1={x(24)} x2={x(24)} y1="0" y2={innerHeight} />
					<text class="midlab" x={x(24) + 4} y="10">{L.midnight}</text>
					{#each train as r, i (i)}
						<circle class="train" cx={x(r.hour)} cy={yS(r.temp)} r="3.5" />
						<circle class="train" cx={x(r.hour + 24)} cy={yS(r.temp)} r="3.5" />
					{/each}
					{#each test as r, i (i)}
						<circle class="test" cx={x(i)} cy={yS(r.temp)} r="3.5" />
					{/each}
					{#if mode === 'model'}
						<path class="curve algo" d={curvePath(algo.model, enc, x, yS)} />
					{/if}
					<path class="curve you" d={curvePath(yours, 'sincos', x, yS)} />
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: L.legTrain, color: 'var(--series-1)', kind: 'dot' },
					{ label: L.legTest, color: 'var(--series-1)', kind: 'ring' },
					{ label: L.legYours, color: 'var(--series-3)' },
					...(mode === 'model'
						? [{ label: fill(L.legAlgo, { enc: encLabel[enc] }), color: 'var(--series-2)' }]
						: [])
				]}
			/>
		</div>
	</div>

	<div class="readout">
		<Scoreboard
			metric={L.metric}
			yours={yourTest}
			best={best.test}
			bestLabel={L.best}
			tolerance={0.01}
			format={f2}
		/>
		<div>
			<p class="subhead">{L.tableTitle}</p>
			<table class="tabular">
				<thead>
					<tr>
						<th scope="col">{L.colEnc}</th>
						<th scope="col">{L.colCols}</th>
						<th scope="col">{L.colTrain}</th>
						<th scope="col">{L.colTest}</th>
					</tr>
				</thead>
				<tbody>
					{#each fits as f (f.enc)}
						<tr class:sel={mode === 'model' && f.enc === enc}>
							<th scope="row">{encLabel[f.enc]}</th>
							<td>{COLUMNS[f.enc]}</td>
							<td>{f2(f.train)}</td>
							<td>{f2(f.test)}</td>
						</tr>
					{/each}
					<tr class="yours">
						<th scope="row">{L.rowYours}</th>
						<td>2</td>
						<td>{f2(yourTrain)}</td>
						<td>{f2(yourTest)}</td>
					</tr>
				</tbody>
			</table>
		</div>
		{#if mode === 'model'}<p class="note strong">{algoNote}</p>{/if}
		<p class="note">{fill(L.wrap, { d: f2(ringDist) })}</p>
	</div>
</div>

<PythonPanel
	code={pythonCyclical({ train, test, level, wSin: arrow.x, wCos: arrow.y })}
	label={lang === 'de' ? 'Python-Code: zyklische Merkmale' : 'Python code: cyclical features'}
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
		gap: 0.4rem;
	}
	.charts {
		display: grid;
		grid-template-columns: minmax(220px, 1fr) minmax(0, 1.8fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.clock,
	.plot {
		min-width: 0;
	}
	.subhead {
		margin: 0 0 0.25rem;
		font-size: 0.9rem;
		font-weight: 600;
	}
	.ring {
		fill: none;
		stroke: var(--border);
		stroke-width: 1.5;
	}
	.hour {
		fill: var(--series-1);
		stroke: var(--surface);
	}
	.hour.empty {
		fill: var(--surface);
		stroke: var(--series-1);
		stroke-width: 1.5;
	}
	.hlab {
		font-size: 0.75rem;
		fill: var(--ink-2);
	}
	.arrow {
		stroke-width: 3;
		stroke-linecap: round;
	}
	.arrow.you {
		stroke: var(--series-3);
	}
	.arrow.algo {
		stroke: var(--series-2);
	}
	.tip.you {
		fill: var(--series-3);
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.tip.algo {
		fill: var(--series-2);
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.train {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 0.8;
	}
	.test {
		fill: none;
		stroke: var(--series-1);
		stroke-width: 1.2;
		opacity: 0.7;
	}
	.curve {
		fill: none;
		stroke-width: 2.5;
	}
	.curve.you {
		stroke: var(--series-3);
	}
	.curve.algo {
		stroke: var(--series-2);
	}
	.mid {
		stroke: var(--ink-2);
		stroke-dasharray: 4 3;
	}
	.midlab {
		font-size: 0.75rem;
		fill: var(--ink-2);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: start;
	}
	table {
		border-collapse: collapse;
		font-size: 0.85rem;
		width: 100%;
	}
	th,
	td {
		text-align: right;
		padding: 0.2rem 0.4rem;
		border-bottom: 1px solid var(--border);
	}
	th:first-child {
		text-align: left;
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	tr.sel {
		background: color-mix(in srgb, var(--series-2) 14%, transparent);
	}
	tr.yours th {
		font-style: italic;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0.25rem 0 0;
	}
	.note.strong {
		color: var(--ink);
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.charts {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
