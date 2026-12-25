<script lang="ts">
	import { untrack } from 'svelte';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { APPLICATION_FEATURES } from '#lib/data/applications.ts';
	import {
		allOrders,
		coalitionValue,
		orderContributions,
		shapleyValues,
		type Shapley
	} from '#lib/ml/explain.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import { loanModel } from '../model.ts';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Button from '#lib/ui/Button.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import Waterfall, { type WaterfallRow } from './Waterfall.svelte';
	import { python } from './python.ts';

	const P = APPLICATION_FEATURES.length;
	/** Rows of the test set: clearly approved, clearly rejected, the noise feature gets a share, a close call. */
	const APPLICANTS = [
		{ id: 'approved', row: 15 },
		{ id: 'rejected', row: 24 },
		{ id: 'noise', row: 46 },
		{ id: 'close', row: 99 }
	] as const;
	type ApplicantId = (typeof APPLICANTS)[number]['id'];
	/** The running average is drawn after this many shuffled orders. */
	const CHECKPOINTS = [
		1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40, 55, 75, 100, 140, 200, 280, 400, 560, 720
	];

	const text = {
		en: {
			who: 'Applicant',
			approved: 'Clearly approved',
			rejected: 'Clearly rejected',
			noise: 'Number counts',
			close: 'Close call',
			desc: {
				approved: 'High income, low debt: the model is almost sure this loan is repaid.',
				rejected: 'Low income, high debt: the model expects a default.',
				noise: 'An average case, yet the application number moves the prediction.',
				close: 'Right on the edge: the prediction is almost exactly 0.5.'
			},
			features: {
				income: 'Income',
				debtRatio: 'Debt ratio',
				yearsInJob: 'Years in job',
				age: 'Age',
				district: 'District',
				code: 'Application no.'
			},
			units: { income: ' k€', debtRatio: ' %' },
			summary:
				'P(repaid) for this applicant is {p}, for the average applicant {base}: a difference of {diff} to share out among the six features.',
			pickFirst: 'Click the features in the order you want to add them:',
			chipsLabel: 'Features not yet added',
			next: 'All six are in. Click a feature to start a new order.',
			step: 'Step {k}',
			base: 'base value {v}',
			prediction: 'prediction {v}',
			xAxis: 'P(repaid)',
			youChart:
				'Waterfall chart: starting from the base value, each feature you clicked moves the predicted probability up or down by its contribution, ending at the prediction.',
			algChart:
				'Waterfall chart of the Shapley values, sorted by size: from the base value, each feature moves the predicted probability to the prediction.',
			resetOrder: 'Restart this order',
			random: 'Random order',
			clearAll: 'Forget all orders',
			tried: 'Orders tried: {n}',
			noneTried: 'No order finished yet.',
			lastOrders: 'Latest:',
			colFeature: 'Feature',
			colValue: 'Value',
			colThis: 'This order',
			colAvg: 'Average, {n} tried',
			colAvgNone: 'Average',
			colRunning: 'Average after {k} orders',
			colShapley: 'Shapley value',
			tableLabel: 'Contributions per feature',
			distance: 'Distance to the Shapley values',
			distanceNote:
				'Sum over the six features of |your average − Shapley value|. Lower is better; it is 0 when every order has been averaged.',
			exact: 'Exact Shapley values',
			yours: 'Your average',
			run: 'Average over all 720 orders',
			again: 'Average again',
			ready:
				'The exact Shapley values from all 720 orders are shown. Press the button to watch the average build up.',
			running: 'Average of the first {k} of 720 orders (shuffled).',
			sum: 'Sum of the contributions: {sum}, which is exactly the difference {diff}.',
			noScore: 'Finish one order and the scoreboard compares your average with the exact values.',
			sorted: 'Sorted by size.'
		},
		de: {
			who: 'Antrag',
			approved: 'Klar genehmigt',
			rejected: 'Klar abgelehnt',
			noise: 'Nummer zählt',
			close: 'Knapp',
			desc: {
				approved:
					'Hohes Einkommen, wenig Schulden: Das Modell ist fast sicher, dass der Kredit zurückgezahlt wird.',
				rejected: 'Niedriges Einkommen, hohe Schulden: Das Modell erwartet einen Zahlungsausfall.',
				noise: 'Ein Durchschnittsfall, und trotzdem verschiebt die Antragsnummer die Vorhersage.',
				close: 'Genau auf der Kippe: Die Vorhersage liegt fast exakt bei 0,5.'
			},
			features: {
				income: 'Einkommen',
				debtRatio: 'Schuldenquote',
				yearsInJob: 'Jahre im Job',
				age: 'Alter',
				district: 'Bezirk',
				code: 'Antragsnr.'
			},
			units: { income: ' T€', debtRatio: ' %' },
			summary:
				'P(zurückgezahlt) ist für diesen Antrag {p}, für den durchschnittlichen Antrag {base}: ein Unterschied von {diff}, der sich auf die sechs Merkmale verteilen soll.',
			pickFirst: 'Klicke die Merkmale in der Reihenfolge an, in der du sie hinzufügen willst:',
			chipsLabel: 'Noch nicht hinzugefügte Merkmale',
			next: 'Alle sechs sind drin. Klicke ein Merkmal, um eine neue Reihenfolge zu beginnen.',
			step: 'Schritt {k}',
			base: 'Basiswert {v}',
			prediction: 'Vorhersage {v}',
			xAxis: 'P(zurückgezahlt)',
			youChart:
				'Wasserfalldiagramm: Ausgehend vom Basiswert verschiebt jedes angeklickte Merkmal die vorhergesagte Wahrscheinlichkeit um seinen Beitrag nach oben oder unten, bis zur Vorhersage.',
			algChart:
				'Wasserfalldiagramm der Shapley-Werte, nach Größe sortiert: Ausgehend vom Basiswert bringt jedes Merkmal die vorhergesagte Wahrscheinlichkeit näher an die Vorhersage.',
			resetOrder: 'Diese Reihenfolge neu beginnen',
			random: 'Zufällige Reihenfolge',
			clearAll: 'Alle Reihenfolgen vergessen',
			tried: 'Probierte Reihenfolgen: {n}',
			noneTried: 'Noch keine Reihenfolge fertig.',
			lastOrders: 'Zuletzt:',
			colFeature: 'Merkmal',
			colValue: 'Wert',
			colThis: 'Diese Reihenfolge',
			colAvg: 'Mittel, {n} probiert',
			colAvgNone: 'Mittel',
			colRunning: 'Mittel nach {k} Reihenfolgen',
			colShapley: 'Shapley-Wert',
			tableLabel: 'Beiträge pro Merkmal',
			distance: 'Abstand zu den Shapley-Werten',
			distanceNote:
				'Summe über die sechs Merkmale von |dein Mittel − Shapley-Wert|. Kleiner ist besser; er ist 0, wenn über alle Reihenfolgen gemittelt wurde.',
			exact: 'Exakte Shapley-Werte',
			yours: 'Dein Mittel',
			run: 'Über alle 720 Reihenfolgen mitteln',
			again: 'Noch einmal mitteln',
			ready:
				'Gezeigt sind die exakten Shapley-Werte aus allen 720 Reihenfolgen. Drück den Knopf, um das Mittel entstehen zu sehen.',
			running: 'Mittel der ersten {k} von 720 Reihenfolgen (gemischt).',
			sum: 'Summe der Beiträge: {sum}, genau der Unterschied {diff}.',
			noScore:
				'Schließe eine Reihenfolge ab, dann vergleicht die Anzeige dein Mittel mit den exakten Werten.',
			sorted: 'Nach Größe sortiert.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const f3 = (v: number) => fmt(lang, v, 3);
	const signed = (v: number) => (v >= 0 ? '+' : '') + f3(v);

	const model = loanModel();
	const name = (j: number) => L.features[APPLICATION_FEATURES[j]];

	let who = $state<ApplicantId>('approved');
	let mode = $state<'manual' | 'model'>('manual');
	/** Features clicked so far in the order being built. */
	let current = $state<number[]>([]);
	/** Finished orders with the contributions they gave. */
	let tried = $state<{ order: number[]; contributions: number[] }[]>([]);
	let randomCount = $state(0);
	let ran = $state(false);
	const stepper = new Stepper({ interval: 120 });
	$effect(() => () => stepper.pause());

	const applicant = $derived(APPLICANTS.find((a) => a.id === who)!);
	const x = $derived(model.Xtest[applicant.row]);

	// Per applicant (memoised): the 2^6 coalition values and the exact Shapley values
	interface Prepared {
		exact: Shapley;
		table: number[];
		/** Running average over the shuffled orders at every checkpoint. */
		path: number[][];
	}
	const prepared: Record<number, Prepared> = {};
	function prepare(row: number): Prepared {
		const hit = prepared[row];
		if (hit) return hit;
		const xr = model.Xtest[row];
		const exact = shapleyValues(model.proba, xr, model.Xtrain);
		const table: number[] = [];
		for (let mask = 0; mask < 1 << P; mask++) {
			const S = APPLICATION_FEATURES.flatMap((_, f) => (mask & (1 << f) ? [f] : []));
			table.push(coalitionValue(model.proba, xr, model.Xtrain, S));
		}
		// Shuffled order of all 720 orders, so every prefix is a fair sample
		const orders = allOrders(P);
		const rng = createRng(7);
		for (let i = orders.length - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[orders[i], orders[j]] = [orders[j], orders[i]];
		}
		const sum = new Array<number>(P).fill(0);
		const path: number[][] = [];
		orders.forEach((order, k) => {
			let mask = 0;
			for (const f of order) {
				sum[f] += table[mask | (1 << f)] - table[mask];
				mask |= 1 << f;
			}
			if (CHECKPOINTS.includes(k + 1)) path.push(sum.map((s) => s / (k + 1)));
		});
		const out = { exact, table, path };
		prepared[row] = out;
		return out;
	}
	const prep = $derived(prepare(applicant.row));
	const exact = $derived(prep.exact);

	function resetAll() {
		stepper.pause();
		stepper.load(0, { play: false });
		current = [];
		tried = [];
		randomCount = 0;
		ran = false;
	}
	$effect(() => {
		if (who) untrack(resetAll);
	});

	// You: the order being built
	const partial = $derived(orderContributions(model.proba, x, model.Xtrain, current));
	function addFeature(f: number) {
		if (current.length === P) current = [f];
		else if (current.includes(f)) return;
		else current = [...current, f];
		if (current.length === P) finish(current);
	}
	function finish(order: number[]) {
		const r = orderContributions(model.proba, x, model.Xtrain, order);
		tried = [...tried, { order, contributions: r.contributions }];
	}
	function randomOrder() {
		const rng = createRng(100 + randomCount++);
		const order = Array.from({ length: P }, (_, i) => i);
		for (let i = P - 1; i > 0; i--) {
			const j = Math.floor(rng.next() * (i + 1));
			[order[i], order[j]] = [order[j], order[i]];
		}
		current = order;
		finish(order);
	}
	const average = $derived(
		tried.length
			? APPLICATION_FEATURES.map(
					(_, f) => tried.reduce((s, o) => s + o.contributions[f], 0) / tried.length
				)
			: null
	);
	const distance = (v: number[]) => v.reduce((s, a, f) => s + Math.abs(a - exact.values[f]), 0);

	// Algorithm: exact, or the running average
	const showingRun = $derived(mode === 'model' && ran);
	const runValues = $derived(showingRun ? prep.path[stepper.index] : exact.values);
	const runCount = $derived(CHECKPOINTS[stepper.index] ?? 720);
	function run() {
		ran = true;
		stepper.load(prep.path.length);
	}

	const sortedIdx = $derived(
		APPLICATION_FEATURES.map((_, f) => f).sort(
			(a, b) => Math.abs(exact.values[b]) - Math.abs(exact.values[a])
		)
	);

	const rows = $derived.by<WaterfallRow[]>(() => {
		if (mode === 'manual') {
			return Array.from({ length: P }, (_, k) => {
				const f = current[k];
				if (f === undefined)
					return { label: fill(L.step, { k: k + 1 }), from: null, to: null, text: '' };
				const c = partial.contributions[f];
				return {
					label: `${k + 1}. ${name(f)}`,
					from: partial.values[k],
					to: partial.values[k + 1],
					text: signed(c)
				};
			});
		}
		let acc = exact.base;
		return sortedIdx.map((f) => {
			const c = runValues[f];
			const row = { label: name(f), from: acc, to: acc + c, text: signed(c) };
			acc += c;
			return row;
		});
	});

	const diff = $derived(exact.prediction - exact.base);
	const lastTried = $derived(tried.slice(-3).reverse());

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const whoOptions = $derived(APPLICANTS.map((a) => ({ value: a.id, label: L[a.id] })));

	const rawValue = (f: number) => {
		const feat = APPLICATION_FEATURES[f];
		const unit = (L.units as Record<string, string>)[feat] ?? '';
		return `${x[f]}${unit}`;
	};

	const scoreYours = $derived(
		mode === 'manual'
			? average
				? distance(average)
				: null
			: showingRun
				? distance(runValues)
				: null
	);
	const orderText = (o: number[]) => o.map((f) => name(f)).join(' → ');
</script>

<div class="panel sim">
	<div class="fields">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<div class="field">
			<span class="label">{L.who}</span>
			<SegmentedControl label={L.who} options={whoOptions} bind:value={who} />
		</div>
	</div>

	<div class="applicant">
		<dl class="values tabular">
			{#each APPLICATION_FEATURES as f, j (f)}
				<div>
					<dt>{L.features[f]}</dt>
					<dd>{rawValue(j)}</dd>
				</div>
			{/each}
		</dl>
		<p class="note">
			{L.desc[who]}
			{fill(L.summary, { p: f3(exact.prediction), base: f3(exact.base), diff: signed(diff) })}
		</p>
	</div>

	{#if mode === 'manual'}
		<div class="build">
			<p class="note" id="pick-help">
				{current.length === P ? L.next : L.pickFirst}
			</p>
			<div class="chips" role="group" aria-label={L.chipsLabel}>
				{#each APPLICATION_FEATURES as f, j (f)}
					{@const used = current.length < P && current.includes(j)}
					<button type="button" class="chip" disabled={used} onclick={() => addFeature(j)}>
						{L.features[f]}
					</button>
				{/each}
			</div>
			<div class="buttons">
				<Button onclick={() => (current = [])} disabled={current.length === 0}
					>{L.resetOrder}</Button
				>
				<Button onclick={randomOrder}>{L.random}</Button>
				<Button onclick={resetAll} disabled={tried.length === 0 && current.length === 0}>
					{L.clearAll}
				</Button>
			</div>
		</div>
	{:else}
		<div class="buttons">
			<Button variant="primary" onclick={run}>{ran ? L.again : L.run}</Button>
			<Button onclick={resetAll} disabled={!ran}>{t(lang, 'controls.reset')}</Button>
		</div>
		<PlayControls {stepper} />
	{/if}

	<div class="main">
		<div class="plot">
			<Waterfall
				{rows}
				base={exact.base}
				prediction={exact.prediction}
				baseLabel={fill(L.base, { v: f3(exact.base) })}
				predictionLabel={fill(L.prediction, { v: f3(exact.prediction) })}
				color={mode === 'manual' ? 'var(--series-3)' : 'var(--series-2)'}
				label={mode === 'manual' ? L.youChart : L.algChart}
				xLabel={L.xAxis}
				format={(v) => fmt(lang, v, 1)}
			/>
		</div>
	</div>

	<div class="lower">
		<div class="readout">
			{#if mode === 'manual'}
				<p class="note">
					<strong>{fill(L.tried, { n: tried.length })}</strong>
					{#if lastTried.length}
						<br />{L.lastOrders}
					{:else}
						<br />{L.noneTried}
					{/if}
				</p>
				{#if lastTried.length}
					<ul class="orders">
						{#each lastTried as o, i (tried.length - i)}
							<li>{orderText(o.order)}</li>
						{/each}
					</ul>
				{/if}
			{:else}
				<p class="note">
					{showingRun ? fill(L.running, { k: runCount }) : L.ready}
				</p>
			{/if}
			{#if scoreYours !== null}
				<Scoreboard
					metric={L.distance}
					yours={scoreYours}
					yoursLabel={mode === 'model' ? t(lang, 'fit.current') : L.yours}
					yoursColor={mode === 'model' ? 'var(--series-2)' : undefined}
					best={0}
					bestLabel={L.exact}
					matchedText=""
					showGap={false}
					format={f3}
				/>
				<p class="note">{L.distanceNote}</p>
			{:else if mode === 'manual'}
				<p class="note">{L.noScore}</p>
			{/if}
		</div>
		<table class="contrib tabular">
			<caption>{L.tableLabel}</caption>
			<thead>
				<tr>
					<th scope="col">{L.colFeature}</th>
					<th scope="col">{L.colValue}</th>
					{#if mode === 'manual'}
						<th scope="col">{L.colThis}</th>
						<th scope="col">{tried.length ? fill(L.colAvg, { n: tried.length }) : L.colAvgNone}</th>
					{:else}
						{#if showingRun}
							<th scope="col">{fill(L.colRunning, { k: runCount })}</th>
						{/if}
						<th scope="col">{L.colShapley}</th>
					{/if}
				</tr>
			</thead>
			<tbody>
				{#each APPLICATION_FEATURES as f, j (f)}
					<tr>
						<th scope="row">{L.features[f]}</th>
						<td>{rawValue(j)}</td>
						{#if mode === 'manual'}
							<td>{current.includes(j) ? signed(partial.contributions[j]) : '–'}</td>
							<td>{average ? signed(average[j]) : '–'}</td>
						{:else}
							{#if showingRun}
								<td>{signed(runValues[j])}</td>
							{/if}
							<td>{signed(exact.values[j])}</td>
						{/if}
					</tr>
				{/each}
			</tbody>
			<tfoot>
				<tr>
					<th scope="row" colspan="2">Σ</th>
					{#if mode === 'manual'}
						<td
							>{current.length ? signed(partial.contributions.reduce((a, b) => a + b, 0)) : '–'}</td
						>
						<td>{average ? signed(average.reduce((a, b) => a + b, 0)) : '–'}</td>
					{:else}
						{#if showingRun}
							<td>{signed(runValues.reduce((a, b) => a + b, 0))}</td>
						{/if}
						<td>{signed(exact.values.reduce((a, b) => a + b, 0))}</td>
					{/if}
				</tr>
			</tfoot>
		</table>
	</div>
	<p class="note">
		{fill(L.sum, { sum: signed(exact.values.reduce((a, b) => a + b, 0)), diff: signed(diff) })}
		{mode === 'model' ? L.sorted : ''}
	</p>
</div>

<PythonPanel
	code={python({ row: applicant.row, order: tried.length ? tried[tried.length - 1].order : null })}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.fields {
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
	.applicant {
		display: grid;
		gap: 0.5rem;
	}
	.values {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(9.5rem, 1fr));
		gap: 0.3rem 1rem;
		margin: 0;
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.6rem 0.9rem;
	}
	.values div {
		display: flex;
		justify-content: space-between;
		gap: 0.5rem;
		font-size: 0.9rem;
	}
	.values dt {
		color: var(--ink-2);
	}
	.values dd {
		margin: 0;
		font-weight: 600;
	}
	.build {
		display: grid;
		gap: 0.6rem;
	}
	.chips,
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.chip {
		border-radius: 999px;
		padding: 0.4rem 0.9rem;
		font-size: 0.9rem;
		font-weight: 600;
		cursor: pointer;
		border: 1.5px solid var(--series-3-ink, var(--series-3));
		background: var(--surface);
		color: var(--ink);
	}
	.chip:hover:not(:disabled) {
		background: color-mix(in srgb, var(--series-3) 20%, transparent);
	}
	.chip:disabled {
		cursor: default;
		opacity: 0.45;
		border-color: var(--border);
	}
	.lower {
		display: grid;
		grid-template-columns: minmax(220px, 1fr) minmax(0, 1.6fr);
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
		gap: 0.6rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.orders {
		margin: 0;
		padding-left: 1.1rem;
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.contrib {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.88rem;
	}
	.contrib caption {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
	}
	.contrib td {
		white-space: nowrap;
	}
	.contrib th,
	.contrib td {
		padding: 0.25rem 0.5rem;
		text-align: right;
		border-bottom: 1px solid var(--border);
	}
	.contrib th[scope='row'],
	.contrib thead th:first-child {
		text-align: left;
	}
	.contrib thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	.contrib tfoot th,
	.contrib tfoot td {
		font-weight: 700;
		border-bottom: none;
	}
	@media (max-width: 720px) {
		.lower {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
