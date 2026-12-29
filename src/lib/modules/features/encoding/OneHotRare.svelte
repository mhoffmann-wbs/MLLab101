<!--
	One-hot encoding with rare and unseen categories. You: decide for each district whether it
	keeps its own column or goes into a shared "other" column (which also takes districts never
	seen in training). Algorithm: OneHotEncoder(min_frequency=k, handle_unknown=…). Test RMSE.
-->
<script lang="ts">
	import type { Snippet } from 'svelte';
	import { scaleLinear, scaleBand } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitLinear, mseLinear, predictRow, type LinearModel } from '#lib/ml/linear.ts';
	import { fitOneHot, INFREQUENT, oneHot, type HandleUnknown } from '#lib/ml/features.ts';
	import {
		RARE_DISTRICTS,
		RARE_PREMIUM,
		rareDistrictFlats,
		type RareDistrict,
		type RareFlat
	} from '#lib/data/features.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonOneHotRare } from './python.ts';

	let { mode, header }: { mode: 'manual' | 'model'; header: Snippet } = $props();

	const text = {
		en: {
			names: {
				Harbour: 'Harbour',
				Hillside: 'Hillside',
				Market: 'Market',
				Station: 'Station',
				Northfield: 'Northfield',
				Brookside: 'Brookside',
				Meadows: 'Meadows',
				Newfield: 'Newfield'
			},
			togglesTitle: 'Your encoder: own column or "other"?',
			own: 'own column',
			other: 'other',
			toggle: '{n}, {k} training flats: {s}. Press to switch.',
			help: 'Click a district to move it between its own column and the shared "other" column. A district that never appeared in training, such as Newfield, also goes to "other", or gets all zeros if there is no "other" column.',
			minFreq: 'min_frequency',
			minOff: '1 (off)',
			unknown: 'handle_unknown',
			chartTitle: 'Rent shift per district, relative to Market',
			chart:
				'Dot plot with one row per district. A filled dot shows the shift the model gives the district, a hollow diamond the true premium. Districts that share a column have the same shift.',
			xAxis: 'Shift (€)',
			flats: '{k} flats',
			flat1: '1 flat',
			newLabel: 'new',
			legModel: 'the model’s shift',
			legTrue: 'true premium',
			metric: 'RMSE on test flats (€)',
			stats: 'RMSE: train {a} €, test {b} €. {k} district columns.',
			errorTitle: 'transform() fails on the test flats:',
			errorMsg: "ValueError: Found unknown categories ['Newfield'] in column 0 during transform",
			errorNote:
				'With the default handle_unknown="error", the encoder refuses any category it has not seen in fit. That is safe, but a model in production would crash on the first flat in Newfield.',
			tableTitle: 'Encoded rows: the rare districts and two test flats in Newfield',
			colDistrict: 'district',
			colSet: 'set',
			setTrain: 'train',
			setTest: 'test',
			noteIgnore:
				'"ignore" gives an unknown district a row of zeros. The model then predicts with the intercept alone, a rent that belongs to no district in particular.',
			noteInfrequent:
				'"infrequent_if_exist" puts an unknown district into the infrequent column, together with the rare ones. That pays off when new categories resemble the rare ones, as small new districts often do.',
			noteNoGroup:
				'With min_frequency=1 nothing is grouped, so there is no infrequent column: the rare districts keep weights fitted to one or two flats, and an unknown district gets zeros.'
		},
		de: {
			names: {
				Harbour: 'Hafen',
				Hillside: 'Am Hang',
				Market: 'Markt',
				Station: 'Bahnhof',
				Northfield: 'Nordfeld',
				Brookside: 'Bachufer',
				Meadows: 'Wiesengrund',
				Newfield: 'Neufeld'
			},
			togglesTitle: 'Dein Kodierer: eigene Spalte oder „Sonstige“?',
			own: 'eigene Spalte',
			other: 'Sonstige',
			toggle: '{n}, {k} Trainingswohnungen: {s}. Drücken zum Umschalten.',
			help: 'Klick auf einen Stadtteil, um ihn zwischen eigener Spalte und der gemeinsamen Spalte „Sonstige“ zu verschieben. Ein Stadtteil, der im Training nie vorkam, wie Neufeld, landet ebenfalls in „Sonstige“, oder bekommt lauter Nullen, wenn es keine Spalte „Sonstige“ gibt.',
			minFreq: 'min_frequency',
			minOff: '1 (aus)',
			unknown: 'handle_unknown',
			chartTitle: 'Mietverschiebung pro Stadtteil, relativ zu Markt',
			chart:
				'Punktdiagramm mit einer Zeile pro Stadtteil. Ein gefüllter Punkt zeigt die Verschiebung, die das Modell dem Stadtteil gibt, eine hohle Raute den wahren Aufschlag. Stadtteile, die sich eine Spalte teilen, haben dieselbe Verschiebung.',
			xAxis: 'Verschiebung (€)',
			flats: '{k} Wohnungen',
			flat1: '1 Wohnung',
			newLabel: 'neu',
			legModel: 'Verschiebung des Modells',
			legTrue: 'wahrer Aufschlag',
			metric: 'RMSE auf Testwohnungen (€)',
			stats: 'RMSE: Training {a} €, Test {b} €. {k} Stadtteil-Spalten.',
			errorTitle: 'transform() scheitert an den Testwohnungen:',
			errorMsg: "ValueError: Found unknown categories ['Newfield'] in column 0 during transform",
			errorNote:
				'Mit dem Standard handle_unknown="error" verweigert der Kodierer jede Kategorie, die er in fit nicht gesehen hat. Das ist sicher, aber ein Modell im Einsatz würde bei der ersten Wohnung in Neufeld abstürzen.',
			tableTitle: 'Kodierte Zeilen: die seltenen Stadtteile und zwei Testwohnungen in Neufeld',
			colDistrict: 'Stadtteil',
			colSet: 'Set',
			setTrain: 'Training',
			setTest: 'Test',
			noteIgnore:
				'„ignore“ gibt einem unbekannten Stadtteil eine Zeile aus Nullen. Das Modell sagt dann allein mit dem Achsenabschnitt vorher, eine Miete, die zu keinem bestimmten Stadtteil gehört.',
			noteInfrequent:
				'„infrequent_if_exist“ steckt einen unbekannten Stadtteil in die Spalte „infrequent“, zusammen mit den seltenen. Das zahlt sich aus, wenn neue Kategorien den seltenen ähneln, wie es kleine neue Stadtteile oft tun.',
			noteNoGroup:
				'Mit min_frequency=1 wird nichts zusammengelegt, es gibt also keine Spalte „infrequent“: Die seltenen Stadtteile behalten Gewichte, die an ein oder zwei Wohnungen angepasst sind, und ein unbekannter Stadtteil bekommt Nullen.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const name = (d: RareDistrict) => L.names[d];
	const flatsText = (k: number) => (k === 1 ? L.flat1 : fill(L.flats, { k }));

	const { train, test } = rareDistrictFlats();
	const yTrain = train.map((r) => r.rent);
	const yTest = test.map((r) => r.rent);
	const counts = Object.fromEntries(
		RARE_DISTRICTS.map((d) => [d, train.filter((r) => r.district === d).length])
	) as Record<RareDistrict, number>;
	const SEEN = RARE_DISTRICTS.filter((d) => counts[d] > 0);
	const OTHER = 'other';

	interface Encoded {
		columns: string[];
		/** Throws for an unknown category when the encoder is set to 'error'. */
		transform: (rows: RareFlat[]) => number[][];
	}
	interface Result {
		enc: Encoded;
		model: LinearModel;
		train: number;
		/** null when transforming the test flats fails. */
		test: number | null;
		shift: Record<RareDistrict, number | null>;
	}

	const rmse = (m: LinearModel, X: number[][], y: number[]) => Math.sqrt(mseLinear(m, X, y));
	function evaluate(enc: Encoded): Result {
		const X = train.map((r, i) => [r.size, ...enc.transform(train)[i]]);
		const model = fitLinear(X, yTrain);
		const at0 = (d: RareDistrict) => {
			try {
				return predictRow(model, [0, ...enc.transform([{ size: 0, district: d, rent: 0 }])[0]]);
			} catch {
				return null;
			}
		};
		const market = at0('Market') as number;
		const shift = Object.fromEntries(
			RARE_DISTRICTS.map((d) => {
				const v = at0(d);
				return [d, v === null ? null : v - market];
			})
		) as Record<RareDistrict, number | null>;
		let testRmse: number | null;
		try {
			const Zt = enc.transform(test);
			testRmse = rmse(
				model,
				test.map((r, i) => [r.size, ...Zt[i]]),
				yTest
			);
		} catch {
			testRmse = null;
		}
		return { enc, model, train: rmse(model, X, yTrain), test: testRmse, shift };
	}

	/** sklearn's encoder: OneHotEncoder(min_frequency=k, handle_unknown=h). */
	function sklearnEncoder(k: number, h: HandleUnknown): Encoded {
		const f = fitOneHot(
			train.map((r) => r.district),
			k,
			h
		);
		return { columns: f.columns, transform: (rows) => f.transform(rows.map((r) => r.district)) };
	}
	/** Your encoder: the districts marked "other" share one column, which also takes unknown ones. */
	function yourEncoder(own: Record<string, boolean>): Encoded {
		const kept = SEEN.filter((d) => own[d]).sort();
		const columns = kept.length < SEEN.length ? [...kept, OTHER] : kept;
		const map = (d: string) =>
			kept.includes(d as RareDistrict) ? d : columns.includes(OTHER) ? OTHER : '\u0000none';
		return {
			columns,
			transform: (rows) =>
				oneHot(
					rows.map((r) => map(r.district)),
					columns,
					'none',
					'ignore'
				).Z
		};
	}

	const DEFAULT_K = 3;
	const DEFAULT_H: HandleUnknown = 'infrequent_if_exist';
	const allOwn = () => Object.fromEntries(SEEN.map((d) => [d, true])) as Record<string, boolean>;
	const reference = evaluate(sklearnEncoder(DEFAULT_K, DEFAULT_H));

	let own = $state<Record<string, boolean>>(allOwn());
	let minFrequency = $state(DEFAULT_K);
	let handleUnknown = $state<HandleUnknown>(DEFAULT_H);

	const shown = $derived(mode === 'manual');
	const yours = $derived(evaluate(yourEncoder(own)));
	const algo = $derived(evaluate(sklearnEncoder(minFrequency, handleUnknown)));
	const view = $derived(shown ? yours : algo);

	function reset() {
		own = allOwn();
		minFrequency = DEFAULT_K;
		handleUnknown = DEFAULT_H;
	}

	const kOptions = $derived(
		[1, 2, 3, 5].map((k) => ({ value: k, label: k === 1 ? L.minOff : String(k) }))
	);
	const hOptions = (['error', 'ignore', 'infrequent_if_exist'] as const).map((h) => ({
		value: h,
		label: h
	}));

	const colName = (c: string) =>
		c === INFREQUENT ? 'infrequent' : c === OTHER ? L.other : name(c as RareDistrict);
	const tableRows = [
		...train.filter((r) => counts[r.district] < 3),
		...test.filter((r) => r.district === 'Newfield').slice(0, 2)
	];
	const tableZ = $derived.by(() => {
		try {
			return tableRows.map((r) => view.enc.transform([r])[0]);
		} catch {
			return tableRows.map((r) => (r.district === 'Newfield' ? null : view.enc.transform([r])[0]));
		}
	});
	const X_DOMAIN: [number, number] = [-250, 450];
	const color = $derived(shown ? 'var(--series-3)' : 'var(--series-2)');
	const fmt0 = (v: number) => fmt(lang, v, 0);
	const note = $derived(
		minFrequency === 1
			? L.noteNoGroup
			: handleUnknown === 'ignore'
				? L.noteIgnore
				: L.noteInfrequent
	);
</script>

<div class="panel sim">
	{@render header()}

	{#if shown}
		<div>
			<p class="subhead">{L.togglesTitle}</p>
			<div class="toggles">
				{#each SEEN as d (d)}
					<button
						type="button"
						class="toggle"
						class:other={!own[d]}
						aria-pressed={!own[d]}
						aria-label={fill(L.toggle, { n: name(d), k: counts[d], s: own[d] ? L.own : L.other })}
						onclick={() => (own[d] = !own[d])}
					>
						<span class="tname">{name(d)}</span>
						<span class="tstate">{flatsText(counts[d])} · {own[d] ? L.own : L.other}</span>
					</button>
				{/each}
			</div>
			<p class="note">{L.help}</p>
		</div>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{L.minFreq}</span>
				<SegmentedControl label={L.minFreq} options={kOptions} bind:value={minFrequency} />
			</div>
			<div class="field">
				<span class="label">{L.unknown}</span>
				<SegmentedControl label={L.unknown} options={hOptions} bind:value={handleUnknown} />
			</div>
		</div>
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot">
			<p class="subhead">{L.chartTitle}</p>
			<Chart label={L.chart} height={300} margin={{ top: 6, right: 16, bottom: 40, left: 150 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(X_DOMAIN).range([0, innerWidth])}
					{@const y = scaleBand<string>()
						.domain([...RARE_DISTRICTS])
						.range([0, innerHeight])
						.padding(0.3)}
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={7} format={fmt0} />
					<line class="zero" x1={x(0)} x2={x(0)} y1="0" y2={innerHeight} />
					{#each RARE_DISTRICTS as d (d)}
						{@const cy = (y(d) ?? 0) + y.bandwidth() / 2}
						{@const v = view.shift[d]}
						<line class="row" x1="0" x2={innerWidth} y1={cy} y2={cy} />
						<text
							class="rowlab"
							class:rare={counts[d] < 3}
							x="-8"
							y={cy}
							dy="-0.15em"
							text-anchor="end">{name(d)}</text
						>
						<text class="rowsub" x="-8" y={cy} dy="1.05em" text-anchor="end"
							>{counts[d] ? flatsText(counts[d]) : L.newLabel}</text
						>
						<path
							class="truth"
							d="M0,-6 L6,0 L0,6 L-6,0 Z"
							transform="translate({x(RARE_PREMIUM[d])},{cy})"
						/>
						{#if v !== null}
							<circle cx={x(v)} {cy} r="6" fill={color} class="shift" />
						{/if}
					{/each}
				{/snippet}
			</Chart>
			<ul class="legend">
				<li>
					<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
						><circle r="5" fill={color} /></svg
					>{L.legModel}
				</li>
				<li>
					<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
						><path class="truth" d="M0,-5 L5,0 L0,5 L-5,0 Z" /></svg
					>{L.legTrue}
				</li>
			</ul>
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yours={yours.test ?? 0}
				best={shown ? reference.test : algo.test}
				bestLabel={shown
					? `${t(lang, 'fit.model')}: min_frequency=${DEFAULT_K}`
					: `min_frequency=${minFrequency}, ${handleUnknown}`}
				tolerance={0.01}
				format={(v) => fmt(lang, v, 1)}
			/>
			{#if view.test === null}
				<p class="subhead">{L.errorTitle}</p>
				<pre class="err">{L.errorMsg}</pre>
				<p class="note">{L.errorNote}</p>
			{:else}
				<p class="note tabular">
					{fill(L.stats, {
						a: fmt(lang, view.train, 1),
						b: fmt(lang, view.test, 1),
						k: view.enc.columns.length
					})}
				</p>
			{/if}
			{#if !shown && view.test !== null}
				<p class="note">{note}</p>
			{/if}
		</div>
	</div>

	<div>
		<p class="subhead">{L.tableTitle}</p>
		<div class="scroll">
			<table class="tabular">
				<thead>
					<tr>
						<th>{L.colDistrict}</th>
						<th>{L.colSet}</th>
						{#each view.enc.columns as c (c)}
							<th class="num">{colName(c)}</th>
						{/each}
					</tr>
				</thead>
				<tbody>
					{#each tableRows as r, i (i)}
						<tr>
							<td>{name(r.district)}</td>
							<td>{r.district === 'Newfield' ? L.setTest : L.setTrain}</td>
							{#if tableZ[i] === null}
								<td class="errcell" colspan={view.enc.columns.length}>ValueError</td>
							{:else}
								{#each tableZ[i] as v, j (j)}
									<td class="num" class:on={v === 1}>{v}</td>
								{/each}
							{/if}
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	</div>
</div>

<PythonPanel
	label={lang === 'de'
		? 'Python-Code: seltene und neue Stadtteile'
		: 'Python code: rare and new districts'}
	code={pythonOneHotRare({
		train,
		test,
		own: SEEN.filter((d) => own[d]),
		minFrequency,
		handleUnknown
	})}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		grid-template-columns: minmax(0, 1fr);
		gap: 1rem;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 2rem;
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
	.toggles {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(9.5rem, 1fr));
		gap: 0.4rem;
		margin-bottom: 0.4rem;
	}
	.toggle {
		display: grid;
		gap: 0.1rem;
		text-align: left;
		padding: 0.4rem 0.6rem;
		border: 1px solid var(--axis);
		border-radius: 8px;
		background: var(--surface-2);
		color: var(--ink);
		font: inherit;
		cursor: pointer;
	}
	.toggle:hover,
	.toggle:focus-visible {
		border-color: var(--ink);
	}
	.toggle.other {
		border-style: dashed;
		background: var(--surface);
	}
	.tname {
		font-weight: 600;
		font-size: 0.9rem;
	}
	.tstate {
		font-size: 0.78rem;
		color: var(--ink-2);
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
	.zero {
		stroke: var(--ink-2);
		stroke-width: 1;
	}
	.row {
		stroke: var(--axis);
		stroke-dasharray: 2 3;
	}
	.rowlab {
		font-size: 0.8rem;
		font-weight: 600;
		fill: var(--ink);
	}
	.rowsub {
		font-size: 0.7rem;
		fill: var(--ink-2);
	}
	.truth {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.shift {
		stroke: var(--surface);
		stroke-width: 1.5;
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
	.err {
		margin: 0;
		padding: 0.5rem;
		font-size: 0.75rem;
		white-space: pre-wrap;
		background: var(--surface);
		border-radius: 6px;
		color: var(--ink);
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
	td.on {
		font-weight: 700;
		color: var(--series-2-ink);
	}
	.errcell {
		color: var(--ink-2);
		font-style: italic;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
