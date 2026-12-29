<!--
	Ordinal encoding, energy-class example: the order is given by the labels (A best … G worst),
	and the end classes are rare. You: put the classes in order, scored on test flats. Algorithm:
	OrdinalEncoder with the order A–G, next to plain one-hot.
-->
<script lang="ts">
	import type { Snippet } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitLinear, mseLinear, predictRow, type LinearModel } from '#lib/ml/linear.ts';
	import { codesFromOrder, oneHot, ordinalEncode } from '#lib/ml/features.ts';
	import {
		ENERGY_CLASSES,
		ENERGY_PREMIUM,
		energyFlats,
		type EnergyClass,
		type EnergyFlat
	} from '#lib/data/features.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { dodge } from './districts.ts';
	import OrderChips from './OrderChips.svelte';
	import { pythonOrdinalEnergy, type EnergyEncoder } from './python.ts';

	let { mode, header }: { mode: 'manual' | 'model'; header: Snippet } = $props();

	const text = {
		en: {
			slotsTitle: 'Your order: which class gets which code?',
			code: 'code {c}',
			chip: 'Class {n}, code {c}. Arrow keys move it.',
			help: 'Drag a class onto another code, or focus it and use the arrow keys. The order is not in the data but in the labels: A is the best class, G the worst.',
			xAxis: 'Living area (m²)',
			yAxis: 'Rent per month (€)',
			chart:
				'Scatter plot of flat size against rent. Each flat is a circle with its energy class letter; training flats are filled, test flats hollow. Seven parallel lines show the model for each class.',
			legTrain: 'training flat',
			legTest: 'test flat',
			legYours: 'your order',
			legAlgo: 'algorithm',
			metric: 'RMSE on test flats (€)',
			trainNote: 'Your order on the training flats: RMSE = {e} €.',
			equation: 'rent ≈ {b} + {s} · size {c} · code',
			encoder: 'Encoder',
			encOneHot: 'one-hot',
			encOrdinal: 'OrdinalEncoder, A–G',
			scoresTitle: 'RMSE (€) of both encoders',
			colEncoder: 'encoder',
			colTrain: 'train',
			colTest: 'test',
			colCols: 'columns',
			tableTitle: 'The encoded table (A, G and six more training flats)',
			colSize: 'size',
			colClass: 'class',
			colCode: 'code',
			shiftTitle: 'Learned shift per class, relative to D',
			colN: 'training flats',
			colShift: 'vs. D',
			colTrue: 'true',
			reveal: 'Show the true premiums',
			revealOn: 'show',
			revealOff: 'hide',
			noteOneHot:
				'Plain one-hot gives A and G their own column each, fitted to a single flat. Both flats happen to be cheap for their class, so A lands far below its true premium and G far below its own. Reveal the true premiums to compare: the test flats in A and G pay for it.',
			noteOrdinal:
				'OrdinalEncoder with the order A–G gives one column and one weight: every step down the scale costs the same. A and G borrow their shift from the trend of all classes, so their single training flats barely matter.'
		},
		de: {
			slotsTitle: 'Deine Reihenfolge: Welche Klasse bekommt welchen Code?',
			code: 'Code {c}',
			chip: 'Klasse {n}, Code {c}. Mit den Pfeiltasten verschieben.',
			help: 'Zieh eine Klasse auf einen anderen Code oder fokussiere sie und nutze die Pfeiltasten. Die Reihenfolge steckt nicht in den Daten, sondern in den Namen: A ist die beste Klasse, G die schlechteste.',
			xAxis: 'Wohnfläche (m²)',
			yAxis: 'Miete pro Monat (€)',
			chart:
				'Streudiagramm von Wohnfläche gegen Miete. Jede Wohnung ist ein Kreis mit dem Buchstaben ihrer Energieklasse; Trainingswohnungen sind gefüllt, Testwohnungen hohl. Sieben parallele Geraden zeigen das Modell für jede Klasse.',
			legTrain: 'Trainingswohnung',
			legTest: 'Testwohnung',
			legYours: 'deine Reihenfolge',
			legAlgo: 'Algorithmus',
			metric: 'RMSE auf Testwohnungen (€)',
			trainNote: 'Deine Reihenfolge auf den Trainingswohnungen: RMSE = {e} €.',
			equation: 'Miete ≈ {b} + {s} · Fläche {c} · Code',
			encoder: 'Kodierer',
			encOneHot: 'One-Hot',
			encOrdinal: 'OrdinalEncoder, A–G',
			scoresTitle: 'RMSE (€) beider Kodierer',
			colEncoder: 'Kodierer',
			colTrain: 'Training',
			colTest: 'Test',
			colCols: 'Spalten',
			tableTitle: 'Die kodierte Tabelle (A, G und sechs weitere Trainingswohnungen)',
			colSize: 'Fläche',
			colClass: 'Klasse',
			colCode: 'Code',
			shiftTitle: 'Gelernte Verschiebung pro Klasse, relativ zu D',
			colN: 'Trainingswohnungen',
			colShift: 'zu D',
			colTrue: 'wahr',
			reveal: 'Wahre Aufschläge zeigen',
			revealOn: 'zeigen',
			revealOff: 'verbergen',
			noteOneHot:
				'Einfaches One-Hot gibt A und G je eine eigene Spalte, angepasst an eine einzige Wohnung. Beide Wohnungen sind zufällig günstig für ihre Klasse, also landet A weit unter seinem wahren Aufschlag und G weit unter seinem. Zeig die wahren Aufschläge zum Vergleich: Die Testwohnungen in A und G bezahlen dafür.',
			noteOrdinal:
				'OrdinalEncoder mit der Reihenfolge A–G ergibt eine Spalte und ein Gewicht: Jede Stufe nach unten kostet gleich viel. A und G leihen sich ihre Verschiebung vom Trend aller Klassen, ihre einzelnen Trainingswohnungen fallen kaum ins Gewicht.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const CLASSES = [...ENERGY_CLASSES];
	const { train, test } = energyFlats();
	const yTrain = train.map((r) => r.rent);
	const yTest = test.map((r) => r.rent);
	const counts = Object.fromEntries(
		CLASSES.map((c) => [c, train.filter((r) => r.energy === c).length])
	) as Record<EnergyClass, number>;

	const SIZE_DOMAIN: [number, number] = [20, 120];
	const RENT_DOMAIN: [number, number] = [400, 1800];

	// --- The three encoders, each fitted on the training flats ---
	const codes = codesFromOrder(CLASSES);
	const encoders: Record<
		EnergyEncoder,
		{ columns: string[]; encode: (rows: EnergyFlat[]) => number[][] }
	> = {
		onehot: {
			columns: CLASSES,
			encode: (rows) =>
				oneHot(
					rows.map((r) => r.energy),
					CLASSES
				).Z
		},
		ordinal: {
			columns: ['code'],
			encode: (rows) =>
				ordinalEncode(
					rows.map((r) => r.energy),
					codes
				).map((v) => [v])
		}
	};
	const ENCODERS: EnergyEncoder[] = ['ordinal', 'onehot'];
	const rmse = (m: LinearModel, X: number[][], y: number[]) => Math.sqrt(mseLinear(m, X, y));
	const fits = Object.fromEntries(
		ENCODERS.map((k) => {
			const enc = encoders[k];
			const X = train.map((r, i) => [r.size, ...enc.encode(train)[i]]);
			const Xt = test.map((r, i) => [r.size, ...enc.encode(test)[i]]);
			const model = fitLinear(X, yTrain);
			/** Prediction at size 0 per class: the line's intercept. */
			const base = Object.fromEntries(
				CLASSES.map((c) => [
					c,
					predictRow(model, [0, ...enc.encode([{ size: 0, energy: c, rent: 0 }])[0]])
				])
			) as Record<EnergyClass, number>;
			return [
				k,
				{
					model,
					base,
					train: rmse(model, X, yTrain),
					test: rmse(model, Xt, yTest),
					Z: enc.encode(train)
				}
			];
		})
	) as Record<
		EnergyEncoder,
		{
			model: LinearModel;
			base: Record<EnergyClass, number>;
			train: number;
			test: number;
			Z: number[][];
		}
	>;

	// --- Your order ---
	/** A scrambled start: the right order is yours to bring. */
	const START: EnergyClass[] = ['D', 'G', 'B', 'E', 'A', 'F', 'C'];
	let order = $state<EnergyClass[]>([...START]);
	let encoder = $state<EnergyEncoder>('ordinal');
	let reveal = $state<'on' | 'off'>('off');

	const yours = $derived.by(() => {
		const c = codesFromOrder(order);
		const enc = (rows: EnergyFlat[]) => rows.map((r) => [r.size, c[r.energy]]);
		const model = fitLinear(enc(train), yTrain);
		return {
			model,
			codes: c,
			train: rmse(model, enc(train), yTrain),
			test: rmse(model, enc(test), yTest)
		};
	});

	function reset() {
		order = [...START];
		encoder = 'ordinal';
		reveal = 'off';
	}

	const shown = $derived(mode === 'manual');
	const fit = $derived(fits[encoder]);
	const encName = $derived<Record<EnergyEncoder, string>>({
		onehot: L.encOneHot,
		ordinal: L.encOrdinal
	});
	const encoderOptions = $derived(ENCODERS.map((k) => ({ value: k, label: encName[k] })));
	const revealOptions = $derived([
		{ value: 'off' as const, label: L.revealOff },
		{ value: 'on' as const, label: L.revealOn }
	]);

	/** Straight line clipped to the plot's rent range. */
	function segment(b: number, w: number) {
		const [x0, x1] = SIZE_DOMAIN;
		const [lo, hi] = RENT_DOMAIN;
		const xa = (lo - b) / w;
		const xb = (hi - b) / w;
		const a = Math.max(x0, Math.min(xa, xb));
		const e = Math.min(x1, Math.max(xa, xb));
		return a < e
			? [
					{ x: a, y: b + w * a },
					{ x: e, y: b + w * e }
				]
			: [];
	}
	const lines = $derived(
		shown
			? CLASSES.map((c) =>
					segment(
						yours.model.intercept + yours.model.weights[1] * yours.codes[c],
						yours.model.weights[0]
					)
				)
			: CLASSES.map((c) => segment(fit.base[c], fit.model.weights[0]))
	);
	const color = $derived(shown ? 'var(--series-3)' : 'var(--series-2)');

	/** Table rows: the A and G training flats first, then six more. */
	const tableRows = (() => {
		const idx = train.map((_, i) => i);
		const rare = idx.filter((i) => counts[train[i].energy] < 3);
		const rest = idx.filter((i) => counts[train[i].energy] >= 3).slice(0, 8 - rare.length);
		return [...rare, ...rest];
	})();
	const signed = (v: number, d = 0) => (v < 0 ? '−' : '+') + ' ' + fmt(lang, Math.abs(v), d);
	const sgn = (v: number) => (v < 0 ? '−' : '+') + fmt(lang, Math.abs(v), 0);
	const fmtNum = (v: number) => String(v);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));
</script>

<div class="panel sim">
	{@render header()}

	{#if shown}
		<div>
			<p class="subhead">{L.slotsTitle}</p>
			<OrderChips
				bind:order
				name={(c) => c}
				codeLabel={(i) => fill(L.code, { c: i })}
				chipLabel={(c, i) => fill(L.chip, { n: c, c: i })}
			/>
			<p class="note">{L.help}</p>
		</div>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{L.encoder}</span>
				<SegmentedControl label={L.encoder} options={encoderOptions} bind:value={encoder} />
			</div>
			<div class="field">
				<span class="label">{L.reveal}</span>
				<SegmentedControl label={L.reveal} options={revealOptions} bind:value={reveal} />
			</div>
		</div>
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={L.chart}
				height={chartHeight}
				margin={{ top: 16, right: 40, bottom: 44, left: 62 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(SIZE_DOMAIN).range([0, innerWidth])}
					{@const y = scaleLinear().domain(RENT_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtNum} />
					{@const labs = dodge(
						lines.map((p) => (p.length ? y(p[1].y) : null)),
						11
					)}
					{#each CLASSES as c, k (c)}
						{@const pts = lines[k]}
						<Line points={pts} xScale={x} yScale={y} {color} width={2} />
						{#if pts.length}
							<text
								class="lab"
								style:fill={shown ? 'var(--ink-2)' : 'var(--series-2-ink)'}
								x={x(pts[1].x) + 5}
								y={labs[k]}
								dy="0.32em">{c}</text
							>
						{/if}
					{/each}
					{#each train as r, i (i)}
						<g class="flat train" transform="translate({x(r.size)},{y(r.rent)})">
							<circle r="7" />
							<text dy="0.34em">{r.energy}</text>
						</g>
					{/each}
					{#each test as r, i (i)}
						<g class="flat test" transform="translate({x(r.size)},{y(r.rent)})">
							<circle r="7" />
							<text dy="0.34em">{r.energy}</text>
						</g>
					{/each}
				{/snippet}
			</Chart>
			<ul class="legend">
				<li>
					<svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true"
						><g class="flat train"><circle r="7" /></g></svg
					>{L.legTrain}
				</li>
				<li>
					<svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true"
						><g class="flat test"><circle r="7" /></g></svg
					>{L.legTest}
				</li>
				<li>
					<svg width="22" height="14" viewBox="0 0 22 14" aria-hidden="true"
						><line x1="1" x2="21" y1="7" y2="7" stroke={color} stroke-width="2.5" /></svg
					>{shown ? L.legYours : `${L.legAlgo}: ${encName[encoder]}`}
				</li>
			</ul>
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yours={yours.test}
				best={shown ? fits.ordinal.test : fit.test}
				bestLabel={shown ? `${t(lang, 'fit.model')}: ${L.encOrdinal}` : encName[encoder]}
				tolerance={0.01}
				format={(v) => fmt(lang, v, 1)}
			/>
			{#if shown}
				<p class="eq tabular">
					{fill(L.equation, {
						b: fmt(lang, yours.model.intercept, 0),
						s: fmt(lang, yours.model.weights[0], 2),
						c: signed(yours.model.weights[1], 1)
					})}
				</p>
				<p class="note tabular">{fill(L.trainNote, { e: fmt(lang, yours.train, 1) })}</p>
			{:else}
				<p class="subhead">{L.scoresTitle}</p>
				<table class="tabular">
					<thead>
						<tr>
							<th>{L.colEncoder}</th>
							<th class="num">{L.colCols}</th>
							<th class="num">{L.colTrain}</th>
							<th class="num">{L.colTest}</th>
						</tr>
					</thead>
					<tbody>
						{#each ENCODERS as k (k)}
							<tr class:sel={k === encoder}>
								<th scope="row">{encName[k]}</th>
								<td class="num">{encoders[k].columns.length}</td>
								<td class="num">{fmt(lang, fits[k].train, 1)}</td>
								<td class="num">{fmt(lang, fits[k].test, 1)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			{/if}
		</div>
	</div>

	{#if !shown}
		<div class="algo">
			<div>
				<p class="subhead">{L.tableTitle}</p>
				<div class="scroll">
					<table class="tabular">
						<thead>
							<tr>
								<th>{L.colSize}</th>
								<th>{L.colClass}</th>
								{#each encoders[encoder].columns as c (c)}
									<th class="num">{c === 'code' ? L.colCode : c}</th>
								{/each}
							</tr>
						</thead>
						<tbody>
							{#each tableRows as i (i)}
								<tr>
									<td>{train[i].size}</td>
									<td>{train[i].energy}</td>
									{#each fit.Z[i] as v, j (j)}
										<td class="num" class:on={encoder !== 'ordinal' && v === 1}>{v}</td>
									{/each}
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</div>
			<div>
				<p class="subhead">{L.shiftTitle}</p>
				<table class="tabular">
					<thead>
						<tr>
							<th></th>
							<th class="num">{L.colN}</th>
							<th class="num">{L.colShift}</th>
							{#if reveal === 'on'}<th class="num">{L.colTrue}</th>{/if}
						</tr>
					</thead>
					<tbody>
						{#each CLASSES as c (c)}
							<tr class:rare={counts[c] < 3}>
								<th scope="row">{c}</th>
								<td class="num">{counts[c]}</td>
								<td class="num">{sgn(fit.base[c] - fit.base.D)}</td>
								{#if reveal === 'on'}<td class="num">{sgn(ENERGY_PREMIUM[c])}</td>{/if}
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
			<p class="note wide">
				{encoder === 'onehot' ? L.noteOneHot : L.noteOrdinal}
			</p>
		</div>
	{/if}
</div>

<PythonPanel
	label={lang === 'de' ? 'Python-Code: Energieklassen' : 'Python code: energy classes'}
	code={pythonOrdinalEnergy({ train, test, classes: CLASSES, order })}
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
		gap: 0.75rem 2rem;
	}
	.controls :global(> *) {
		min-width: min(100%, 18rem);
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
	.flat circle {
		stroke: var(--series-1);
		stroke-width: 1.2;
	}
	.flat.train circle {
		fill: color-mix(in srgb, var(--series-1) 30%, var(--surface));
	}
	.flat.test circle {
		fill: var(--surface);
		stroke-dasharray: 2 1.5;
	}
	.flat text {
		font-size: 0.6rem;
		font-weight: 700;
		fill: var(--ink);
		text-anchor: middle;
		pointer-events: none;
	}
	.lab {
		font-size: 0.72rem;
		font-weight: 700;
	}
	.legend {
		list-style: none;
		margin: 0.3rem 0 0;
		padding: 0;
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.legend li {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}
	.readout {
		min-width: 0;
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
	.eq {
		font-weight: 700;
		margin: 0.25rem 0 0;
	}
	.algo {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.wide {
		grid-column: 1 / -1;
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
	tbody th {
		font-weight: 600;
	}
	.readout tbody th {
		white-space: normal;
	}
	tr.sel th,
	tr.sel td {
		font-weight: 700;
		color: var(--series-2-ink);
	}
	tr.rare th {
		color: var(--series-2-ink);
	}
	.num {
		text-align: right;
	}
	td.on {
		font-weight: 700;
		color: var(--series-2-ink);
	}
	@media (max-width: 720px) {
		.main,
		.algo {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
