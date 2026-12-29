<!--
	Target encoding of a street with many rare levels. You: choose the smoothing m and whether
	the training rows are encoded in-sample or out-of-fold. Algorithm: TargetEncoder's defaults
	(empirical-Bayes smoothing, 5-fold cross-fitting). Scored by R² on the test flats.
-->
<script lang="ts">
	import { scaleLinear, scaleSqrt } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitLinear, r2Linear } from '#lib/ml/linear.ts';
	import {
		fitTargetEncoder,
		oneHot,
		targetEncode,
		targetEncodeCrossFit,
		type Smooth
	} from '#lib/ml/features.ts';
	import { STREET_TRAIN_SIZE, streetFlats } from '#lib/data/features.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonTarget } from './python.ts';

	const text = {
		en: {
			smooth: 'Smoothing m (pseudo-flats at the overall mean)',
			folds: 'Encode the training flats',
			foldsIn: 'in-sample',
			foldsCv: '5 folds',
			scatterTitle: 'Each training street: its raw mean rent and its encoding',
			scatter:
				'Scatter plot with one circle per street in the training set. Horizontal: the mean rent of its training flats. Vertical: the encoded value. Circle area grows with the number of flats on the street. A dashed diagonal marks no smoothing, a dashed horizontal line the overall mean.',
			xAxis: 'Mean rent of the street’s flats (€)',
			yAxis: 'Encoded value (€)',
			overall: 'overall mean',
			noSmooth: 'no smoothing',
			sizeKey: 'Circle area: flats on the street (1 to {n})',
			barsTitle: 'R² on the training flats and on the test flats',
			train: 'train',
			test: 'test',
			rowSize: 'size only',
			rowOneHot: 'size + one-hot ({k} columns)',
			rowYours: 'size + your encoding',
			rowAlgo: 'size + TargetEncoder',
			metric: 'R² on test flats',
			tableTitle: 'The first 8 training flats',
			colStreet: 'street',
			colCount: 'flats on street',
			colRent: 'rent',
			colCode: 'encoded',
			unseen:
				'{k} of the {n} test flats are on streets that never appear in training. They get the overall mean, {m} €.',
			leakIn:
				'In-sample, a flat’s own rent is part of its encoding. A street with a single flat is encoded as exactly that flat’s rent (with m = 0), so in training the encoded column looks like a perfect predictor. The model leans on it, and on new flats the trust does not pay off.',
			leakCv:
				'With 5 folds, each flat is encoded from the other four folds only. A street whose only flat is in the same fold gets the overall mean: the column no longer knows the answer for the row it describes.',
			auto: 'auto'
		},
		de: {
			smooth: 'Glättung m (Pseudo-Wohnungen beim Gesamtmittel)',
			folds: 'Trainingswohnungen kodieren',
			foldsIn: 'in-sample',
			foldsCv: '5 Folds',
			scatterTitle: 'Jede Trainingsstraße: rohe mittlere Miete und Kodierung',
			scatter:
				'Streudiagramm mit einem Kreis pro Straße im Trainingsset. Waagerecht: die mittlere Miete ihrer Trainingswohnungen. Senkrecht: der kodierte Wert. Die Kreisfläche wächst mit der Zahl der Wohnungen in der Straße. Eine gestrichelte Diagonale markiert „keine Glättung“, eine gestrichelte Waagerechte das Gesamtmittel.',
			xAxis: 'Mittlere Miete der Wohnungen der Straße (€)',
			yAxis: 'Kodierter Wert (€)',
			overall: 'Gesamtmittel',
			noSmooth: 'keine Glättung',
			sizeKey: 'Kreisfläche: Wohnungen in der Straße (1 bis {n})',
			barsTitle: 'R² auf den Trainings- und auf den Testwohnungen',
			train: 'Training',
			test: 'Test',
			rowSize: 'nur Fläche',
			rowOneHot: 'Fläche + One-Hot ({k} Spalten)',
			rowYours: 'Fläche + deine Kodierung',
			rowAlgo: 'Fläche + TargetEncoder',
			metric: 'R² auf Testwohnungen',
			tableTitle: 'Die ersten 8 Trainingswohnungen',
			colStreet: 'Straße',
			colCount: 'Wohnungen in Straße',
			colRent: 'Miete',
			colCode: 'kodiert',
			unseen:
				'{k} der {n} Testwohnungen liegen in Straßen, die im Training nie vorkommen. Sie bekommen das Gesamtmittel, {m} €.',
			leakIn:
				'In-sample steckt die eigene Miete einer Wohnung in ihrer Kodierung. Eine Straße mit nur einer Wohnung wird (bei m = 0) genau mit deren Miete kodiert, also sieht die kodierte Spalte im Training wie ein perfekter Prädiktor aus. Das Modell verlässt sich darauf, und bei neuen Wohnungen zahlt sich das Vertrauen nicht aus.',
			leakCv:
				'Mit 5 Folds wird jede Wohnung nur aus den anderen vier Folds kodiert. Eine Straße, deren einzige Wohnung im selben Fold liegt, bekommt das Gesamtmittel: Die Spalte kennt die Antwort für die Zeile, die sie beschreibt, nicht mehr.',
			auto: 'auto'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const { rows } = streetFlats();
	const train = rows.slice(0, STREET_TRAIN_SIZE);
	const test = rows.slice(STREET_TRAIN_SIZE);
	const st = train.map((r) => r.street);
	const stTest = test.map((r) => r.street);
	const y = train.map((r) => r.rent);
	const yTest = test.map((r) => r.rent);

	/** Training flats per street (static data, so a plain record). */
	const counts: Record<string, number> = {};
	for (const s of st) counts[s] = (counts[s] ?? 0) + 1;
	const streets = Object.keys(counts).sort();
	const maxCount = Math.max(...Object.values(counts));
	const rawMean = fitTargetEncoder(st, y, 0).encodings;
	const unseen = stTest.filter((s) => !(s in counts)).length;

	/** Train and test R² of rent ~ size + extra columns. */
	function score(extra: number[][], extraTest: number[][]) {
		const X = train.map((r, i) => [r.size, ...extra[i]]);
		const Xt = test.map((r, i) => [r.size, ...extraTest[i]]);
		const m = fitLinear(X, y);
		return { train: r2Linear(m, X, y), test: r2Linear(m, Xt, yTest) };
	}
	function encode(smooth: Smooth, crossFit: boolean) {
		const enc = fitTargetEncoder(st, y, smooth);
		const z = crossFit ? targetEncodeCrossFit(st, y, smooth) : targetEncode(st, enc);
		const zTest = targetEncode(stTest, enc);
		return {
			enc,
			z,
			...score(
				z.map((v) => [v]),
				zTest.map((v) => [v])
			)
		};
	}

	const sizeOnly = score(
		train.map(() => []),
		test.map(() => [])
	);
	const oneHotScore = score(oneHot(st, streets).Z, oneHot(stTest, streets, 'none', 'ignore').Z);
	const algo = encode('auto', true);

	const STEPS = [0, 1, 2, 5, 10, 20, 50, 100];
	const START = 0;
	let mode = $state<'manual' | 'model'>('manual');
	let smoothIdx = $state(START);
	let folds = $state<'in' | 'cv'>('in');
	const yours = $derived(encode(STEPS[smoothIdx], folds === 'cv'));
	const shown = $derived(mode === 'manual');
	const view = $derived(shown ? yours : algo);
	const viewCv = $derived(shown ? folds === 'cv' : true);

	function reset() {
		smoothIdx = START;
		folds = 'in';
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const foldOptions = $derived([
		{ value: 'in' as const, label: L.foldsIn },
		{ value: 'cv' as const, label: L.foldsCv }
	]);

	const means = Object.values(rawMean);
	const pad = 60;
	const DOMAIN: [number, number] = [
		Math.floor((Math.min(...means) - pad) / 100) * 100,
		Math.ceil((Math.max(...means) + pad) / 100) * 100
	];
	const fmtNum = (v: number) => fmt(lang, v, 0);
	const color = $derived(shown ? 'var(--series-3)' : 'var(--series-2)');

	const barRows = $derived([
		{ label: L.rowSize, s: sizeOnly, kind: 'ref' },
		{ label: fill(L.rowOneHot, { k: streets.length }), s: oneHotScore, kind: 'ref' },
		{ label: shown ? L.rowYours : L.rowAlgo, s: view, kind: shown ? 'yours' : 'algo' }
	]);
	const pct = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`;
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if shown}
		<div class="controls">
			<Slider
				label={L.smooth}
				bind:value={smoothIdx}
				min={0}
				max={STEPS.length - 1}
				step={1}
				format={(i) => String(STEPS[i])}
			/>
			<div class="field">
				<span class="label">{L.folds}</span>
				<SegmentedControl label={L.folds} options={foldOptions} bind:value={folds} />
			</div>
		</div>
	{:else}
		<p class="note">TargetEncoder(smooth="auto", cv=KFold(5), target_type="continuous")</p>
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot">
			<p class="subhead">{L.scatterTitle}</p>
			<Chart label={L.scatter} height={320} margin={{ top: 12, right: 16, bottom: 44, left: 72 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(DOMAIN).range([0, innerWidth])}
					{@const yS = scaleLinear().domain(DOMAIN).range([innerHeight, 0])}
					{@const r = scaleSqrt().domain([1, maxCount]).range([3.5, 11])}
					<AxisY scale={yS} {innerWidth} label={L.yAxis} grid ticks={5} format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={5} format={fmtNum} />
					<line
						class="ref"
						x1={x(DOMAIN[0])}
						y1={yS(DOMAIN[0])}
						x2={x(DOMAIN[1])}
						y2={yS(DOMAIN[1])}
					/>
					<text class="reflab" x={x(DOMAIN[1]) - 4} y={yS(DOMAIN[1]) + 12} text-anchor="end"
						>{L.noSmooth}</text
					>
					<line class="ref" x1="0" x2={innerWidth} y1={yS(view.enc.mean)} y2={yS(view.enc.mean)} />
					<text class="reflab" x="4" y={yS(view.enc.mean) - 5}>{L.overall}</text>
					{#each streets as s (s)}
						<circle
							class="dot"
							cx={x(rawMean[s])}
							cy={yS(view.enc.encodings[s])}
							r={r(counts[s])}
							fill={color}
						/>
					{/each}
				{/snippet}
			</Chart>
			<p class="note">{fill(L.sizeKey, { n: maxCount })}</p>
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yours={yours.test}
				best={algo.test}
				bestLabel={t(lang, 'fit.model')}
				higherIsBetter
				tolerance={0.003}
				format={(v) => fmt(lang, v, 3)}
			/>
			<p class="subhead">{L.barsTitle}</p>
			<div class="bars tabular">
				{#each barRows as row (row.label)}
					<p class="rowlab">{row.label}</p>
					<div class="pair">
						<div class="barline">
							<span class="key">{L.train}</span>
							<div class="track">
								<div class="bar trainbar {row.kind}" style:width={pct(row.s.train)}></div>
							</div>
							<span class="val">{fmt(lang, row.s.train, 3)}</span>
						</div>
						<div class="barline">
							<span class="key">{L.test}</span>
							<div class="track">
								<div class="bar {row.kind}" style:width={pct(row.s.test)}></div>
							</div>
							<span class="val">{fmt(lang, row.s.test, 3)}</span>
						</div>
					</div>
				{/each}
			</div>
		</div>
	</div>

	<div class="algo">
		<div>
			<p class="subhead">{L.tableTitle}</p>
			<div class="scroll">
				<table class="tabular">
					<thead>
						<tr>
							<th>{L.colStreet}</th>
							<th class="num">{L.colCount}</th>
							<th class="num">{L.colRent}</th>
							<th class="num">{L.colCode}</th>
						</tr>
					</thead>
					<tbody>
						{#each train.slice(0, 8) as row, i (i)}
							<tr>
								<td>{row.street}</td>
								<td class="num">{counts[row.street]}</td>
								<td class="num">{fmt(lang, row.rent, 0)}</td>
								<td class="num"><strong>{fmt(lang, view.z[i], 0)}</strong></td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</div>
		<div class="notes">
			<p class="note">{viewCv ? L.leakCv : L.leakIn}</p>
			<p class="note">
				{fill(L.unseen, { k: unseen, n: test.length, m: fmt(lang, view.enc.mean, 0) })}
			</p>
		</div>
	</div>
</div>

<PythonPanel
	label={lang === 'de' ? 'Python-Code: Target Encoding' : 'Python code: target encoding'}
	code={pythonTarget({
		sizes: rows.map((r) => r.size),
		streets: rows.map((r) => r.street),
		rents: rows.map((r) => r.rent),
		trainSize: STREET_TRAIN_SIZE,
		smooth: shown ? STEPS[smoothIdx] : 'auto',
		crossFit: shown ? folds === 'cv' : true
	})}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		align-items: end;
		gap: 0.75rem 2rem;
	}
	.controls :global(> *) {
		min-width: min(100%, 16rem);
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
	.main,
	.algo {
		display: grid;
		grid-template-columns: minmax(0, 1.4fr) minmax(240px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.subhead {
		margin: 0 0 0.3rem;
		font-weight: 700;
		font-size: 0.95rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.notes {
		display: grid;
		gap: 0.5rem;
	}
	.ref {
		stroke: var(--ink-2);
		stroke-dasharray: 4 3;
		stroke-width: 1;
	}
	.reflab {
		font-size: 0.7rem;
		fill: var(--ink-2);
	}
	.dot {
		fill-opacity: 0.6;
		stroke: var(--surface);
		stroke-width: 1;
	}
	.bars {
		display: grid;
		gap: 0.15rem;
		font-size: 0.8rem;
	}
	.rowlab {
		margin: 0.35rem 0 0;
		font-weight: 600;
	}
	.pair {
		display: grid;
		gap: 2px;
	}
	.barline {
		display: grid;
		grid-template-columns: 4.2rem minmax(0, 1fr) 2.8rem;
		align-items: center;
		gap: 0.4rem;
		color: var(--ink-2);
	}
	.val {
		text-align: right;
		color: var(--ink);
	}
	.track {
		height: 0.7rem;
		background: var(--surface);
		border-radius: 2px;
	}
	.bar {
		height: 100%;
		border-radius: 2px;
		background: var(--series-1);
	}
	.bar.yours {
		background: var(--series-3);
	}
	.bar.algo {
		background: var(--series-2);
	}
	.bar.trainbar {
		opacity: 0.45;
	}
	.scroll {
		overflow-x: auto;
	}
	table {
		border-collapse: collapse;
		font-size: 0.85rem;
		width: 100%;
	}
	th,
	td {
		padding: 0.2rem 0.5rem;
		text-align: left;
		border-bottom: 1px solid var(--axis);
		font-weight: 400;
		white-space: nowrap;
	}
	thead th {
		font-weight: 600;
		color: var(--ink-2);
	}
	.num {
		text-align: right;
	}
	@media (max-width: 720px) {
		.main,
		.algo {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
