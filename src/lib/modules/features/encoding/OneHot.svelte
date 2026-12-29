<!--
	One-hot encoding: one 0/1 column per district, so the model learns a free shift per district.
	You: drag each district's line up or down and set the shared slope. Algorithm: least squares,
	with the encoded table, the coefficients and the drop-first switch.
-->
<script lang="ts">
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitLinear, r2Linear } from '#lib/ml/linear.ts';
	import { oneHot, type Drop } from '#lib/ml/features.ts';
	import { DISTRICT_PREMIUM } from '#lib/data/features.ts';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import DistrictChart from './DistrictChart.svelte';
	import {
		data,
		districts,
		DISTRICTS,
		names,
		rents,
		rmse,
		segment,
		sizeOnly,
		sizes,
		type District
	} from './districts.ts';
	import { pythonOneHot } from './python.ts';

	const text = {
		en: {
			slope: 'Slope, shared by all districts (€ per m²)',
			handle: '{n}: {y} € at {x} m². Arrow keys up and down move the line.',
			help: 'Drag the dot on each line up or down, or focus it and use the arrow keys. Every district gets its own level; the slope is the same for all.',
			legYours: 'your lines',
			legAlgo: 'one-hot (algorithm)',
			metric: 'RMSE (€)',
			levelsTitle: 'Your rent for a {p} m² flat',
			r2: 'R² = {r}',
			dropLabel: 'Drop a column',
			dropNone: 'none',
			dropFirst: 'first (Harbour)',
			tableTitle: 'The encoded table (first 8 flats)',
			colSize: 'size',
			colDistrict: 'district',
			colIs: 'is {n}',
			coefTitle: 'What the model learned',
			coefIntercept: 'intercept',
			coefSize: 'size (€ per m²)',
			colCoef: 'coefficient',
			colVs: 'vs. Market',
			colTrue: 'true',
			baseline: 'baseline (dropped)',
			reveal: 'Show the true premiums',
			revealOn: 'show',
			revealOff: 'hide',
			trapNone:
				'With all four columns and an intercept, the columns always add up to 1: they carry the same information as the intercept. This is the dummy variable trap. The solution is no longer unique, so scikit-learn picks the one with the smallest weights, and the shifts are shared between intercept and columns.',
			trapFirst:
				'With Harbour dropped, the intercept is the Harbour rent for a flat of size 0 and every other coefficient is a difference from Harbour. The predictions are the same as with all four columns.',
			same: 'Either way the four lines and the RMSE do not change, only how the shift is split between the intercept and the columns.',
			vsNote:
				'The column "vs. Market" is each coefficient minus Market’s: the shifts relative to Market, whatever the split.'
		},
		de: {
			slope: 'Steigung, für alle Stadtteile gleich (€ pro m²)',
			handle:
				'{n}: {y} € bei {x} m². Mit den Pfeiltasten hoch und runter verschiebst du die Gerade.',
			help: 'Zieh den Punkt auf jeder Geraden nach oben oder unten oder fokussiere ihn und nutze die Pfeiltasten. Jeder Stadtteil bekommt sein eigenes Niveau, die Steigung ist für alle gleich.',
			legYours: 'deine Geraden',
			legAlgo: 'One-Hot (Algorithmus)',
			metric: 'RMSE (€)',
			levelsTitle: 'Deine Miete für eine Wohnung mit {p} m²',
			r2: 'R² = {r}',
			dropLabel: 'Spalte weglassen',
			dropNone: 'keine',
			dropFirst: 'die erste (Hafen)',
			tableTitle: 'Die kodierte Tabelle (erste 8 Wohnungen)',
			colSize: 'Fläche',
			colDistrict: 'Stadtteil',
			colIs: 'ist {n}',
			coefTitle: 'Was das Modell gelernt hat',
			coefIntercept: 'Achsenabschnitt',
			coefSize: 'Fläche (€ pro m²)',
			colCoef: 'Koeff.',
			colVs: 'zu Markt',
			colTrue: 'wahr',
			baseline: 'Basis (weggelassen)',
			reveal: 'Wahre Aufschläge zeigen',
			revealOn: 'zeigen',
			revealOff: 'verbergen',
			trapNone:
				'Mit allen vier Spalten und einem Achsenabschnitt ergeben die Spalten immer zusammen 1: Sie tragen dieselbe Information wie der Achsenabschnitt. Das ist die Dummy-Variablen-Falle. Die Lösung ist nicht mehr eindeutig, daher wählt scikit-learn die mit den kleinsten Gewichten, und die Verschiebungen verteilen sich auf Achsenabschnitt und Spalten.',
			trapFirst:
				'Ist Hafen weggelassen, ist der Achsenabschnitt die Hafen-Miete einer Wohnung der Größe 0, und jeder andere Koeffizient ist ein Unterschied zu Hafen. Die Vorhersagen sind dieselben wie mit allen vier Spalten.',
			same: 'So oder so ändern sich die vier Geraden und der RMSE nicht, nur die Aufteilung der Verschiebung auf Achsenabschnitt und Spalten.',
			vsNote:
				'Die Spalte „zu Markt“ ist jeder Koeffizient minus der von Markt: die Verschiebungen relativ zu Markt, egal wie aufgeteilt wurde.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const name = (d: District) => names[lang][d];

	/** Your lines are described by their rent at PIVOT m² and one shared slope. */
	const PIVOT = 70;
	/** Each district's handle sits at its own size, so the four handles never overlap. */
	const HANDLE_X: Record<District, number> = {
		Harbour: 40,
		Hillside: 60,
		Market: 80,
		Station: 100
	};
	const SLOPE_RANGE: [number, number] = [0, 20];
	const startSlope = Number(sizeOnly.weights[0].toFixed(1));
	const startLevel = Math.round((sizeOnly.intercept + sizeOnly.weights[0] * PIVOT) / 5) * 5;
	const startLevels = () =>
		Object.fromEntries(DISTRICTS.map((d) => [d, startLevel])) as Record<District, number>;

	let mode = $state<'manual' | 'model'>('manual');
	let slope = $state(startSlope);
	let levels = $state<Record<District, number>>(startLevels());
	let drop = $state<Drop>('none');
	let reveal = $state<'on' | 'off'>('off');

	const yourPred = (d: District, x: number) => levels[d] + slope * (x - PIVOT);
	const yoursRmse = $derived(
		Math.sqrt(
			data.reduce((s, r) => s + (r.rent - yourPred(r.district, r.size)) ** 2, 0) / data.length
		)
	);

	const handles = $derived<Point[]>(
		DISTRICTS.map((d) => ({ x: HANDLE_X[d], y: yourPred(d, HANDLE_X[d]) }))
	);
	function setHandles(next: Point[]) {
		const k = next.findIndex((p, i) => p.y !== handles[i].y);
		if (k < 0) return;
		const d = DISTRICTS[k];
		levels[d] = Math.round(next[k].y - slope * (HANDLE_X[d] - PIVOT));
	}
	const districtAt = (x: number) => DISTRICTS.find((d) => HANDLE_X[d] === x) ?? DISTRICTS[0];

	// One-hot: the drop switch changes how the shift is split, never the predictions.
	const oh = $derived.by(() => {
		const { Z, names: cols } = oneHot(districts, DISTRICTS, drop);
		const X = sizes.map((s, i) => [s, ...Z[i]]);
		const model = fitLinear(X, rents);
		return { Z, cols, model, r2: r2Linear(model, X, rents), rmse: rmse(model, X) };
	});
	/** Shift of each district in the model, including the dropped one (0 + intercept). */
	const shift = $derived(
		Object.fromEntries(
			DISTRICTS.map((d) => {
				const k = oh.cols.indexOf(d);
				return [d, k < 0 ? 0 : oh.model.weights[1 + k]];
			})
		) as Record<District, number>
	);
	const vsMarket = $derived(
		Object.fromEntries(DISTRICTS.map((d) => [d, shift[d] - shift.Market])) as Record<
			District,
			number
		>
	);
	const maxBar = $derived(Math.max(...DISTRICTS.map((d) => Math.abs(shift[d])), 1) * 1.05);

	function reset() {
		slope = startSlope;
		levels = startLevels();
		drop = 'none';
		reveal = 'off';
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const dropOptions = $derived([
		{ value: 'none' as const, label: L.dropNone },
		{ value: 'first' as const, label: L.dropFirst }
	]);
	const revealOptions = $derived([
		{ value: 'off' as const, label: L.revealOff },
		{ value: 'on' as const, label: L.revealOn }
	]);
	const sgn = (v: number, d = 0) => (v < 0 ? '−' : '+') + fmt(lang, Math.abs(v), d);
	const shown = $derived(mode === 'manual');

	const lines = $derived(
		shown
			? DISTRICTS.map((d) => segment(levels[d] - slope * PIVOT, slope))
			: DISTRICTS.map((d) => segment(oh.model.intercept + shift[d], oh.model.weights[0]))
	);
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if shown}
		<div class="controls">
			<Slider
				label={L.slope}
				bind:value={slope}
				min={SLOPE_RANGE[0]}
				max={SLOPE_RANGE[1]}
				step={0.1}
				format={(v) => fmt(lang, v, 1)}
			/>
		</div>
		<p class="note">{L.help}</p>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{L.dropLabel}</span>
				<SegmentedControl label={L.dropLabel} options={dropOptions} bind:value={drop} />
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
		<DistrictChart
			{lines}
			color={shown ? 'var(--series-3)' : 'var(--series-2)'}
			legend={shown ? L.legYours : L.legAlgo}
		>
			{#snippet overlay({ x, y, innerWidth, innerHeight })}
				{#if shown}
					<DraggablePoints
						bind:points={() => handles, setHandles}
						xScale={x}
						yScale={y}
						{innerWidth}
						{innerHeight}
						stepY={5}
						radius={8}
						color="var(--series-3)"
						describe={(p) =>
							fill(L.handle, {
								n: name(districtAt(p.x)),
								y: fmt(lang, p.y, 0),
								x: fmt(lang, p.x, 0)
							})}
					/>
				{/if}
			{/snippet}
		</DistrictChart>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yours={yoursRmse}
				best={oh.rmse}
				bestLabel={t(lang, 'fit.model')}
				tolerance={0.01}
				format={(v) => fmt(lang, v, 1)}
			/>
			{#if shown}
				<p class="subhead">{fill(L.levelsTitle, { p: PIVOT })}</p>
				<ul class="levels tabular">
					{#each DISTRICTS as d (d)}
						<li><span>{name(d)}</span><strong>{fmt(lang, levels[d], 0)} €</strong></li>
					{/each}
				</ul>
			{:else}
				<p class="note tabular">{fill(L.r2, { r: fmt(lang, oh.r2, 3) })}</p>
			{/if}
		</div>
	</div>

	{#if !shown}
		<div class="algo">
			<div>
				<p class="subhead">{L.tableTitle}</p>
				<div class="scroll">
					<table class="tab tabular">
						<thead>
							<tr>
								<th>{L.colSize}</th>
								<th>{L.colDistrict}</th>
								{#each oh.cols as n (n)}
									<th class="num">{fill(L.colIs, { n: name(n as District) })}</th>
								{/each}
							</tr>
						</thead>
						<tbody>
							{#each data.slice(0, 8) as r, i (i)}
								<tr>
									<td>{r.size}</td>
									<td>{name(r.district)}</td>
									{#each oh.Z[i] as v, j (j)}
										<td class="num" class:on={v === 1}>{v}</td>
									{/each}
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</div>

			<div>
				<p class="subhead">{L.coefTitle}</p>
				<p class="note tabular">
					{L.coefIntercept}: <strong>{fmt(lang, oh.model.intercept, 0)} €</strong> · {L.coefSize}:
					<strong>{fmt(lang, oh.model.weights[0], 2)}</strong>
				</p>
				<table class="coef tabular">
					<thead>
						<tr>
							<th></th>
							<th>{L.colCoef}</th>
							<th></th>
							<th class="num">{L.colVs}</th>
							{#if reveal === 'on'}<th class="num">{L.colTrue}</th>{/if}
						</tr>
					</thead>
					<tbody>
						{#each DISTRICTS as d (d)}
							{@const isDropped = drop === 'first' && d === DISTRICTS[0]}
							<tr>
								<th scope="row">{name(d)}</th>
								<td class="num">{isDropped ? '–' : sgn(shift[d])}</td>
								<td class="barcell">
									{#if isDropped}
										<span class="note">{L.baseline}</span>
									{:else}
										<div class="track">
											<div
												class="bar"
												style:width="{(Math.abs(shift[d]) / maxBar) * 50}%"
												style:left={shift[d] < 0
													? `${50 - (Math.abs(shift[d]) / maxBar) * 50}%`
													: '50%'}
											></div>
										</div>
									{/if}
								</td>
								<td class="num">{sgn(vsMarket[d])}</td>
								{#if reveal === 'on'}<td class="num">{sgn(DISTRICT_PREMIUM[d])}</td>{/if}
							</tr>
						{/each}
					</tbody>
				</table>
				<p class="note">{L.vsNote}</p>
			</div>
			<p class="note">{drop === 'none' ? L.trapNone : L.trapFirst} {L.same}</p>
		</div>
	{/if}
</div>

<PythonPanel
	label={lang === 'de' ? 'Python-Code: One-Hot-Kodierung' : 'Python code: one-hot encoding'}
	code={pythonOneHot({
		sizes,
		districts,
		rents,
		categories: [...DISTRICTS],
		pivot: PIVOT,
		slope,
		levels,
		drop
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
	.levels {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		gap: 0.15rem;
		font-size: 0.9rem;
	}
	.levels li {
		display: flex;
		justify-content: space-between;
		gap: 1rem;
	}
	.algo {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.algo > .note:last-child {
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
	.num {
		text-align: right;
	}
	td.on {
		font-weight: 700;
		color: var(--series-2-ink);
	}
	.barcell {
		width: 40%;
		min-width: 110px;
	}
	.track {
		position: relative;
		height: 0.9rem;
	}
	.track::before {
		content: '';
		position: absolute;
		left: 50%;
		top: 0;
		bottom: 0;
		width: 1px;
		background: var(--ink-2);
	}
	.bar {
		position: absolute;
		top: 2px;
		bottom: 2px;
		background: var(--series-2);
		border-radius: 2px;
	}
	@media (max-width: 720px) {
		.main,
		.algo {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
