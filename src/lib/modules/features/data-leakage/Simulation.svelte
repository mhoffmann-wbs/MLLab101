<script lang="ts">
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		atCheckout,
		LOAN_FEATURES,
		LOAN_FUTURE_FEATURES,
		newLoans,
		pastLoans,
		type LoanFeature
	} from '#lib/data/features.ts';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import {
		cvAccuracy,
		fitColumns,
		forwardSelect,
		liveAccuracy,
		predictLoan,
		type SelectionStep
	} from './select.ts';
	import { python } from './python.ts';

	const text = {
		en: {
			columns: 'Columns the model may use',
			columnsHint:
				'Switch columns on or off. Use “When is it known?” to check each one: the model must predict at checkout.',
			names: {
				pages: 'Pages of the book',
				prevLate: 'Earlier late returns of the member',
				examSeason: 'Loan in exam season (0/1)',
				memberYears: 'Years of membership',
				reminders: 'Reminder letters sent'
			},
			short: {
				pages: 'Pages',
				prevLate: 'Earlier late',
				examSeason: 'Exam season',
				memberYears: 'Years',
				reminders: 'Reminders'
			},
			when: 'When is it known?',
			known: {
				pages: 'At checkout: it is printed in the catalogue.',
				prevLate: 'At checkout: it comes from the member’s history.',
				examSeason: 'At checkout: it depends only on today’s date.',
				memberYears: 'At checkout: it comes from the member’s card.',
				reminders:
					'Only after the due date: a letter goes out a week after it, and only for late loans.'
			},
			past: 'Past loans (first 6 of {n})',
			late: 'late',
			lateYes: 'late',
			lateNo: 'on time',
			cvTitle: 'Accuracy in cross-validation on past loans',
			liveTitle: 'Accuracy live, on next month’s loans',
			algoCv: 'Algorithm, current step',
			coefTitle: 'What the model learned (fit on all {n} past loans)',
			intercept: 'intercept',
			noColumns: 'No columns: the model always predicts the majority class, “on time”.',
			baseline: 'Always “on time”',
			baselineNote:
				'Always predicting “on time”: {past} on past loans, {live} on next month’s loans.',
			baselineNoLive: 'Always predicting “on time” is right for {past} of the past loans.',
			goLive: 'Go live: next month',
			liveHintYou: 'Fits the model on all past loans and predicts next month at checkout.',
			liveHintAlgo: 'Available after the algorithm has finished.',
			liveGrid:
				'Next month’s {n} loans: {hits} predicted correctly, {miss} wrong. Each cell is one loan.',
			liveResult: '{hits} of {n} loans predicted correctly: {acc}.',
			right: 'right',
			wrong: 'wrong',
			confusion: 'Confusion matrix',
			actual: 'Actual',
			predicted: 'Predicted',
			collapse:
				'The column that made the past so easy is empty at checkout: no letters have been sent yet, so it is 0 for every loan.',
			run: 'Run forward selection',
			rerun: 'Run again',
			candidates: 'Accuracy if this column is added',
			selected: 'selected',
			stopped:
				'No remaining column improves the accuracy, so the search stops. Nothing told it that a reminder letter does not exist yet at checkout.',
			picks: 'Adds “{col}”: the best accuracy of all candidates.',
			start: 'Start with no columns: the model predicts the majority class.',
			algoIdle: 'Press “Run forward selection”. The algorithm adds one column at a time.',
			lateShare: 'Late share: {past} in the past loans, {live} next month.'
		},
		de: {
			columns: 'Spalten, die das Modell nutzen darf',
			columnsHint:
				'Schalte Spalten ein oder aus. Mit „Wann bekannt?“ prüfst du jede einzelne: Das Modell muss an der Ausleihtheke vorhersagen.',
			names: {
				pages: 'Seitenzahl des Buchs',
				prevLate: 'Frühere verspätete Rückgaben des Mitglieds',
				examSeason: 'Ausleihe in der Prüfungszeit (0/1)',
				memberYears: 'Jahre der Mitgliedschaft',
				reminders: 'Gesendete Mahnungen'
			},
			short: {
				pages: 'Seiten',
				prevLate: 'Früher verspätet',
				examSeason: 'Prüfungszeit',
				memberYears: 'Jahre',
				reminders: 'Mahnungen'
			},
			when: 'Wann bekannt?',
			known: {
				pages: 'Bei der Ausleihe: Sie steht im Katalog.',
				prevLate: 'Bei der Ausleihe: Sie stammt aus der Historie des Mitglieds.',
				examSeason: 'Bei der Ausleihe: Sie hängt nur vom heutigen Datum ab.',
				memberYears: 'Bei der Ausleihe: Sie steht auf dem Mitgliedsausweis.',
				reminders:
					'Erst nach dem Fälligkeitsdatum: Eine Woche danach geht ein Brief raus, und nur bei verspäteten Rückgaben.'
			},
			past: 'Vergangene Ausleihen (erste 6 von {n})',
			late: 'verspätet',
			lateYes: 'verspätet',
			lateNo: 'pünktlich',
			cvTitle: 'Genauigkeit in der Kreuzvalidierung auf vergangenen Ausleihen',
			liveTitle: 'Genauigkeit live, auf den Ausleihen des nächsten Monats',
			algoCv: 'Algorithmus, aktueller Schritt',
			coefTitle: 'Was das Modell gelernt hat (Fit auf allen {n} vergangenen Ausleihen)',
			intercept: 'Achsenabschnitt',
			noColumns: 'Keine Spalten: Das Modell sagt immer die Mehrheitsklasse „pünktlich“ voraus.',
			baseline: 'Immer „pünktlich“',
			baselineNote:
				'Immer „pünktlich“ vorherzusagen stimmt bei {past} der vergangenen und bei {live} der Ausleihen des nächsten Monats.',
			baselineNoLive:
				'Immer „pünktlich“ vorherzusagen stimmt bei {past} der vergangenen Ausleihen.',
			goLive: 'Live gehen: nächster Monat',
			liveHintYou:
				'Passt das Modell an alle vergangenen Ausleihen an und sagt den nächsten Monat an der Theke voraus.',
			liveHintAlgo: 'Verfügbar, sobald der Algorithmus fertig ist.',
			liveGrid:
				'Die {n} Ausleihen des nächsten Monats: {hits} richtig, {miss} falsch vorhergesagt. Jedes Feld ist eine Ausleihe.',
			liveResult: '{hits} von {n} Ausleihen richtig vorhergesagt: {acc}.',
			right: 'richtig',
			wrong: 'falsch',
			confusion: 'Konfusionsmatrix',
			actual: 'Tatsächlich',
			predicted: 'Vorhergesagt',
			collapse:
				'Die Spalte, die die Vergangenheit so leicht gemacht hat, ist an der Theke leer: Es wurden noch keine Briefe verschickt, also steht sie bei jeder Ausleihe auf 0.',
			run: 'Vorwärtsauswahl starten',
			rerun: 'Nochmal starten',
			candidates: 'Genauigkeit, wenn diese Spalte dazukommt',
			selected: 'gewählt',
			stopped:
				'Keine übrige Spalte verbessert die Genauigkeit, also hört die Suche auf. Dass es eine Mahnung an der Theke noch gar nicht gibt, hat ihr niemand gesagt.',
			picks: 'Nimmt „{col}“ dazu: die beste Genauigkeit aller Kandidaten.',
			start: 'Start ohne Spalten: Das Modell sagt die Mehrheitsklasse voraus.',
			algoIdle: 'Drück „Vorwärtsauswahl starten“. Der Algorithmus nimmt Spalte für Spalte dazu.',
			lateShare: 'Anteil verspätet: {past} bei den vergangenen Ausleihen, {live} im nächsten Monat.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const pct = (v: number) => `${fmt(lang, v * 100, 1)} %`;

	const past = pastLoans();
	const next = newLoans();
	const checkout = next.map(atCheckout);
	const pastShare = past.reduce((s, l) => s + l.late, 0) / past.length;
	const nextShare = next.reduce((s, l) => s + l.late, 0) / next.length;

	// The naive algorithm, run once: it does not know which columns exist at checkout.
	const steps: SelectionStep[] = forwardSelect(past);
	const algoCols = steps[steps.length - 1].next
		? [...steps[steps.length - 1].selected, steps[steps.length - 1].next!]
		: steps[steps.length - 1].selected;
	const baselinePast = 1 - pastShare;
	const baselineLive = 1 - nextShare;

	let mode = $state<'manual' | 'model'>('manual');
	let chosen = $state<Record<LoanFeature, boolean>>({
		pages: true,
		prevLate: true,
		examSeason: true,
		memberYears: true,
		reminders: false
	});
	let hints = $state<Record<LoanFeature, boolean>>({
		pages: false,
		prevLate: false,
		examSeason: false,
		memberYears: false,
		reminders: false
	});
	let path = $state<SelectionStep[]>([]);
	let liveKey = $state<string | null>(null);
	const stepper = new Stepper({ interval: 1200 });
	$effect(() => () => stepper.pause());

	const yourCols = $derived(LOAN_FEATURES.filter((c) => chosen[c]));
	const step = $derived(path.length ? path[Math.min(stepper.index, path.length - 1)] : null);
	const activeCols = $derived<LoanFeature[]>(mode === 'manual' ? yourCols : (step?.selected ?? []));
	const finished = $derived(mode === 'model' && path.length > 0 && stepper.atEnd);
	const canGoLive = $derived(mode === 'manual' || finished);
	// In Algorithm mode the final model includes the column added in the last step
	const liveCols = $derived<LoanFeature[]>(mode === 'model' && finished ? algoCols : activeCols);
	const liveShown = $derived(liveKey !== null && liveKey === `${mode}:${liveCols.join(',')}`);

	const cvNow = $derived(mode === 'model' ? (step?.cv ?? 0) : cvAccuracy(past, activeCols));
	const fitted = $derived(fitColumns(past, mode === 'model' && finished ? algoCols : activeCols));
	const liveOutcome = $derived.by(() => {
		const preds = checkout.map((l) => predictLoan(fitted, l));
		const ok = preds.map((p, i) => p === next[i].late);
		return { preds, ok, acc: liveAccuracy(fitted, checkout) };
	});
	const algoModel = fitColumns(past, algoCols);
	const algoLive = liveAccuracy(algoModel, checkout);
	const algoCv = steps[steps.length - 1].cv;
	const hits = $derived(liveOutcome.ok.filter(Boolean).length);

	const confusion = $derived.by(() => {
		const m = [
			[0, 0],
			[0, 0]
		];
		next.forEach((l, i) => m[l.late][liveOutcome.preds[i]]++);
		return m;
	});

	function goLive() {
		liveKey = `${mode}:${liveCols.join(',')}`;
	}
	function runSearch() {
		liveKey = null;
		path = steps;
		stepper.load(path.length);
	}
	function reset() {
		stepper.pause();
		path = [];
		stepper.load(0, { play: false });
		liveKey = null;
		chosen = { pages: true, prevLate: true, examSeason: true, memberYears: true, reminders: false };
		hints = {
			pages: false,
			prevLate: false,
			examSeason: false,
			memberYears: false,
			reminders: false
		};
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const signed = (v: number) => (v < 0 ? '−' : '+') + fmt(lang, Math.abs(v), 3);
	const isFuture = (c: LoanFeature) => LOAN_FUTURE_FEATURES.includes(c);
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	<div class="main">
		<div class="left">
			{#if mode === 'manual'}
				<h3>{L.columns}</h3>
				<p class="hint">{L.columnsHint}</p>
				<ul class="cols">
					{#each LOAN_FEATURES as c (c)}
						<li>
							<button
								type="button"
								class="chip"
								aria-pressed={chosen[c]}
								onclick={() => (chosen[c] = !chosen[c])}>{L.names[c]}</button
							>
							<button
								type="button"
								class="link"
								aria-expanded={hints[c]}
								onclick={() => (hints[c] = !hints[c])}>{L.when}</button
							>
							{#if hints[c]}
								<span class="known" class:future={isFuture(c)}>{L.known[c]}</span>
							{/if}
						</li>
					{/each}
				</ul>
			{:else}
				<div class="buttons">
					<Button variant="primary" onclick={runSearch}>{path.length ? L.rerun : L.run}</Button>
				</div>
				<PlayControls {stepper} />
				{#if step}
					<h3>{L.candidates}</h3>
					<ul class="bars">
						{#each step.candidates as c (c.col)}
							<li class:best={c.col === step.next}>
								<span class="bar-name">{L.names[c.col]}</span>
								<span class="bar-val tabular">{pct(c.cv)}</span>
								<span class="bar"><span style:width="{c.cv * 100}%"></span></span>
							</li>
						{/each}
						{#each step.selected as c (c)}
							<li class="chosen">
								<span class="bar-name">{L.names[c]}</span>
								<span class="bar-val">{L.selected}</span>
							</li>
						{/each}
					</ul>
					<p class="note">
						{#if step.next}
							{fill(L.picks, { col: L.names[step.next] })}
						{:else}
							{L.stopped}
						{/if}
					</p>
				{:else}
					<p class="note">{L.algoIdle}</p>
				{/if}
			{/if}
			<div class="buttons">
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		</div>

		<div class="readout">
			{#if liveShown}
				<Scoreboard
					metric={L.liveTitle}
					yours={liveOutcome.acc}
					yoursLabel={mode === 'model' ? t(lang, 'fit.current') : undefined}
					yoursColor={mode === 'model' ? 'var(--series-2)' : undefined}
					best={mode === 'manual' ? algoLive : null}
					bestLabel={t(lang, 'fit.model')}
					matchedText=""
					showGap={false}
					format={pct}
					higherIsBetter
				/>
			{:else}
				<Scoreboard
					metric={L.cvTitle}
					yours={cvNow}
					yoursLabel={mode === 'model' ? L.algoCv : undefined}
					yoursColor={mode === 'model' ? 'var(--series-2)' : undefined}
					best={mode === 'manual' ? algoCv : null}
					bestLabel={t(lang, 'fit.model')}
					matchedText=""
					showGap={false}
					format={pct}
					higherIsBetter
				/>
			{/if}
			<p class="note tabular">
				{liveShown
					? fill(L.baselineNote, { past: pct(baselinePast), live: pct(baselineLive) })
					: fill(L.baselineNoLive, { past: pct(baselinePast) })}
			</p>
			<p class="note tabular">
				{fill(L.lateShare, { past: pct(pastShare), live: pct(nextShare) })}
			</p>

			<h4>{fill(L.coefTitle, { n: past.length })}</h4>
			{#if fitted.model}
				<table class="coef tabular">
					<tbody>
						{#each fitted.cols as c, j (c)}
							<tr><th scope="row">{L.names[c]}</th><td>{signed(fitted.model.weights[j])}</td></tr>
						{/each}
						<tr><th scope="row">{L.intercept}</th><td>{signed(fitted.model.intercept)}</td></tr>
					</tbody>
				</table>
			{:else}
				<p class="note">{L.noColumns}</p>
			{/if}

			<div class="buttons">
				<Button variant="primary" onclick={goLive} disabled={!canGoLive}>{L.goLive}</Button>
			</div>
			{#if !canGoLive}<p class="note">{L.liveHintAlgo}</p>{:else if !liveShown}<p class="note">
					{L.liveHintYou}
				</p>{/if}
		</div>
	</div>

	{#if liveShown}
		<div class="live" role="status">
			<p class="result tabular">
				<strong>{fill(L.liveResult, { hits, n: next.length, acc: pct(liveOutcome.acc) })}</strong>
			</p>
			<div class="live-body">
				<div
					class="grid"
					role="img"
					aria-label={fill(L.liveGrid, { n: next.length, hits, miss: next.length - hits })}
				>
					{#each liveOutcome.ok as ok, i (i)}
						<span class="cell" class:miss={!ok} aria-hidden="true">{ok ? '✓' : '✗'}</span>
					{/each}
				</div>
				<table class="conf tabular">
					<caption>{L.confusion}</caption>
					<thead>
						<tr>
							<th scope="col">{L.actual} \ {L.predicted}</th>
							<th scope="col">{L.lateNo}</th>
							<th scope="col">{L.lateYes}</th>
						</tr>
					</thead>
					<tbody>
						<tr
							><th scope="row">{L.lateNo}</th><td>{confusion[0][0]}</td><td>{confusion[0][1]}</td
							></tr
						>
						<tr
							><th scope="row">{L.lateYes}</th><td>{confusion[1][0]}</td><td>{confusion[1][1]}</td
							></tr
						>
					</tbody>
				</table>
			</div>
			{#if liveCols.some(isFuture)}<p class="note">{L.collapse}</p>{/if}
		</div>
	{/if}

	<div class="table-wrap">
		<table class="data tabular">
			<caption>{fill(L.past, { n: past.length })}</caption>
			<thead>
				<tr>
					{#each LOAN_FEATURES as c (c)}<th scope="col">{L.short[c]}</th>{/each}
					<th scope="col">{L.late}</th>
				</tr>
			</thead>
			<tbody>
				{#each past.slice(0, 6) as l, i (i)}
					<tr>
						{#each LOAN_FEATURES as c (c)}<td>{l[c]}</td>{/each}
						<td>{l.late ? L.lateYes : L.lateNo}</td>
					</tr>
				{/each}
			</tbody>
		</table>
	</div>
</div>

<PythonPanel code={python({ past, next, cols: liveCols })} />

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.sim .label,
	.sim .hint,
	.sim .note {
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.sim .hint,
	.sim .note {
		margin: 0;
	}
	h3,
	h4 {
		margin: 0;
		font-size: 0.95rem;
	}
	h4 {
		font-size: 0.85rem;
		color: var(--ink-2);
		font-weight: 600;
		margin-top: 0.4rem;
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
	.left {
		display: grid;
		gap: 0.6rem;
		min-width: 0;
	}
	.cols,
	.bars {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		gap: 0.5rem;
	}
	.cols li {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.3rem 0.75rem;
	}
	.chip {
		border: 1px solid var(--border);
		background: var(--surface-2);
		color: var(--ink);
		border-radius: 999px;
		padding: 0.3rem 0.8rem;
		font-size: 0.9rem;
		cursor: pointer;
	}
	.chip[aria-pressed='true'] {
		background: var(--accent-fill);
		border-color: var(--accent-fill);
		color: var(--accent-ink);
		font-weight: 600;
	}
	.link {
		background: none;
		border: none;
		padding: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
		text-decoration: underline;
		cursor: pointer;
	}
	.known {
		flex-basis: 100%;
		font-size: 0.85rem;
		color: var(--ink-2);
		padding-left: 0.4rem;
	}
	.known.future {
		color: var(--ink);
		font-weight: 600;
	}
	.bars li {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.1rem 0.75rem;
		font-size: 0.9rem;
	}
	.bars .bar {
		grid-column: 1 / -1;
		height: 8px;
		border-radius: 4px;
		background: var(--grid);
		overflow: hidden;
	}
	.bars .bar span {
		display: block;
		height: 100%;
		background: var(--series-1);
	}
	.bars li.best .bar span {
		background: var(--series-2);
	}
	.bars li.best .bar-name {
		font-weight: 700;
	}
	.bars li.chosen {
		color: var(--ink-2);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	table {
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	.coef th {
		text-align: left;
		font-weight: 400;
		padding: 0.1rem 0.75rem 0.1rem 0;
	}
	.coef td {
		text-align: right;
		font-weight: 600;
	}
	.live {
		display: grid;
		gap: 0.6rem;
		border-top: 1px solid var(--border);
		padding-top: 0.8rem;
	}
	.result {
		margin: 0;
	}
	.live-body {
		display: flex;
		flex-wrap: wrap;
		gap: 1rem 2rem;
		align-items: flex-start;
	}
	.grid {
		display: grid;
		grid-template-columns: repeat(10, 1.7rem);
		gap: 3px;
	}
	.cell {
		height: 1.7rem;
		display: grid;
		place-items: center;
		font-size: 0.85rem;
		border-radius: 4px;
		background: color-mix(in srgb, var(--series-1) 18%, var(--surface));
		color: var(--ink);
	}
	.cell.miss {
		background: color-mix(in srgb, var(--critical) 30%, var(--surface));
		outline: 1.5px solid var(--critical);
		font-weight: 800;
	}
	.conf caption,
	.data caption {
		text-align: left;
		font-size: 0.85rem;
		color: var(--ink-2);
		padding-bottom: 0.3rem;
	}
	.conf th,
	.conf td,
	.data th,
	.data td {
		border: 1px solid var(--border);
		padding: 0.25rem 0.6rem;
		text-align: right;
	}
	.conf th[scope='row'],
	.data th {
		text-align: left;
	}
	.data td {
		white-space: nowrap;
	}
	.table-wrap {
		overflow-x: auto;
	}
	.data th {
		hyphens: none;
		font-weight: 600;
		color: var(--ink-2);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
