<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { LISTING_FEATURES, LISTING_TRAIN_SIZE, listings } from '#lib/data/features.ts';
	import { cvMse, forwardSelection, selectColumns, splitMse } from '#lib/ml/features.ts';
	import { fitLinear, mseLinear } from '#lib/ml/linear.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const rows = listings();
	const P = LISTING_FEATURES.length;
	const X = rows.map((r) => LISTING_FEATURES.map((f) => r[f]));
	const y = rows.map((r) => r.rent);
	const Xtrain = X.slice(0, LISTING_TRAIN_SIZE);
	const ytrain = y.slice(0, LISTING_TRAIN_SIZE);
	const split = {
		train: Array.from({ length: LISTING_TRAIN_SIZE }, (_, i) => i),
		test: Array.from({ length: X.length - LISTING_TRAIN_SIZE }, (_, i) => i + LISTING_TRAIN_SIZE)
	};

	const colsOf = (mask: number) => LISTING_FEATURES.map((_, j) => j).filter((j) => mask & (1 << j));
	const maskOf = (cols: readonly number[]) => cols.reduce((m, j) => m | (1 << j), 0);

	interface Score {
		k: number;
		train: number;
		cv: number;
	}
	const cache: Score[] = [];
	/** Train RMSE (fit and scored on the 30 training rows) and 5-fold CV RMSE of a subset. */
	function scoreOf(mask: number): Score {
		let s: Score | undefined = cache[mask];
		if (!s) {
			const cols = colsOf(mask);
			const Xs = selectColumns(Xtrain, cols);
			const m = fitLinear(Xs, ytrain);
			s = {
				k: cols.length,
				train: Math.sqrt(mseLinear(m, Xs, ytrain)),
				cv: Math.sqrt(cvMse(Xtrain, ytrain, cols))
			};
			cache[mask] = s;
		}
		return s;
	}
	const testOf = (mask: number) => Math.sqrt(splitMse(X, y, colsOf(mask), split));

	// The greedy path (step s = after adding the (s + 1)-th feature), once.
	const path = forwardSelection(Xtrain, ytrain);
	const steps = path.map((s) => {
		const mask = maskOf(s.selected);
		return { ...s, mask, ...scoreOf(mask) };
	});
	const pick = steps.reduce((b, s) => (s.cv < b.cv ? s : b), steps[0]);
	const emptyScore = scoreOf(0);
	/** State 0 of the animation: no columns yet; state s: after adding the s-th column. */
	const states = [
		{
			selected: [] as number[],
			candidates: [] as number[],
			added: -1,
			score: emptyScore.cv ** 2,
			mask: 0,
			...emptyScore
		},
		...steps
	];
	const yMax = Math.ceil(emptyScore.cv / 50) * 50;
	const FULL = (1 << P) - 1;
	const DEFAULT = maskOf([0]);

	const text = {
		en: {
			features: 'Features (switch on to include)',
			f: {
				size: 'living area (m²)',
				distance: 'distance to centre (km)',
				age: 'building age (years)',
				balcony: 'balcony (0/1)',
				floor: 'floor',
				rooms: 'number of rooms',
				photos: 'photos in the listing',
				streetLength: 'length of street name',
				dayListed: 'day of month listed'
			} as Record<(typeof LISTING_FEATURES)[number], string>,
			none: 'no features (mean rent)',
			chart:
				'Chart of the RMSE of every feature subset you have tried, by number of features: training RMSE as diamonds, cross-validation RMSE as dots.',
			algoChart:
				'Line chart of training RMSE and cross-validation RMSE after each step of forward selection, with the CV RMSE of all 512 subsets as light dots.',
			xAxis: 'number of features',
			yAxis: 'RMSE (€)',
			legCv: 'CV RMSE (5 folds)',
			legTrain: 'training RMSE',
			legCurrent: 'current subset',
			legAll: 'CV RMSE of all 512 subsets',
			tried: 'Subsets tried: {n}',
			subset: 'Current subset: {list}',
			train: 'Training RMSE',
			cv: 'CV RMSE',
			metric: 'CV RMSE (€)',
			algoBest: 'Algorithm’s best',
			algoPick: 'Algorithm’s pick',
			yoursHint:
				'Training RMSE can only fall as you add columns. CV RMSE scores rows the fit has not seen.',
			stepStart: 'Step 0: no columns. The model predicts the mean rent.',
			stepOf: 'Step {s}: added {f}.',
			stepNote: 'Candidates tried in this step (CV RMSE, €)',
			selectedAlready: 'already in',
			chosen: 'chosen',
			pickNote: 'The lowest CV RMSE is at {k} features: {list}. The algorithm picks this subset.',
			pickLater: 'The algorithm picks the step with the lowest CV RMSE once it has run to the end.',
			testTitle: 'Test set (the last 20 listings)',
			locked:
				'Locked. These 20 listings were not used for fitting or for choosing. Look at them once, when you are done.',
			unlock: 'Unlock the test set',
			relock: 'Lock it again',
			testYours: 'Your subset',
			testAlgo: 'Algorithm’s pick',
			testStep: 'Algorithm, current step',
			testRmse: 'Test RMSE',
			features_n: 'Features',
			testNote:
				'The more subsets you compare on the same CV folds, the more optimistic the winner’s CV score becomes. Only the test set is an honest check, and only once.',
			reset: 'Reset'
		},
		de: {
			features: 'Features (anschalten zum Einbeziehen)',
			f: {
				size: 'Wohnfläche (m²)',
				distance: 'Entfernung zum Zentrum (km)',
				age: 'Alter des Gebäudes (Jahre)',
				balcony: 'Balkon (0/1)',
				floor: 'Stockwerk',
				rooms: 'Zimmerzahl',
				photos: 'Fotos im Inserat',
				streetLength: 'Länge des Straßennamens',
				dayListed: 'Tag im Monat des Inserats'
			} as Record<(typeof LISTING_FEATURES)[number], string>,
			none: 'keine Features (mittlere Miete)',
			chart:
				'Diagramm des RMSE jeder ausprobierten Feature-Menge nach Anzahl der Features: Trainings-RMSE als Rauten, Kreuzvalidierungs-RMSE als Punkte.',
			algoChart:
				'Liniendiagramm von Trainings-RMSE und Kreuzvalidierungs-RMSE nach jedem Schritt der Vorwärtsauswahl, mit dem CV-RMSE aller 512 Mengen als helle Punkte.',
			xAxis: 'Anzahl Features',
			yAxis: 'RMSE (€)',
			legCv: 'CV-RMSE (5 Folds)',
			legTrain: 'Trainings-RMSE',
			legCurrent: 'aktuelle Menge',
			legAll: 'CV-RMSE aller 512 Mengen',
			tried: 'Ausprobierte Mengen: {n}',
			subset: 'Aktuelle Menge: {list}',
			train: 'Trainings-RMSE',
			cv: 'CV-RMSE',
			metric: 'CV-RMSE (€)',
			algoBest: 'Bester des Algorithmus',
			algoPick: 'Wahl des Algorithmus',
			yoursHint:
				'Der Trainings-RMSE kann mit jeder Spalte nur fallen. Der CV-RMSE bewertet Zeilen, die der Fit nicht gesehen hat.',
			stepStart: 'Schritt 0: keine Spalten. Das Modell sagt die mittlere Miete voraus.',
			stepOf: 'Schritt {s}: {f} hinzugefügt.',
			stepNote: 'In diesem Schritt probierte Kandidaten (CV-RMSE, €)',
			selectedAlready: 'schon dabei',
			chosen: 'gewählt',
			pickNote:
				'Der niedrigste CV-RMSE liegt bei {k} Features: {list}. Diese Menge wählt der Algorithmus.',
			pickLater:
				'Der Algorithmus wählt den Schritt mit dem niedrigsten CV-RMSE, sobald er bis zum Ende gelaufen ist.',
			testTitle: 'Testset (die letzten 20 Inserate)',
			locked:
				'Gesperrt. Diese 20 Inserate wurden weder zum Anpassen noch zum Auswählen benutzt. Schau sie dir einmal an, wenn du fertig bist.',
			unlock: 'Testset entsperren',
			relock: 'Wieder sperren',
			testYours: 'Deine Menge',
			testAlgo: 'Wahl des Algorithmus',
			testStep: 'Algorithmus, aktueller Schritt',
			testRmse: 'Test-RMSE',
			features_n: 'Features',
			testNote:
				'Je mehr Mengen du auf denselben CV-Folds vergleichst, desto optimistischer wird der CV-Wert des Siegers. Nur das Testset ist eine ehrliche Prüfung, und nur einmal.',
			reset: 'Zurücksetzen'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const f1 = (v: number) => fmt(lang, v, 1);
	const names = (mask: number) =>
		mask
			? colsOf(mask)
					.map((j) => L.f[LISTING_FEATURES[j]])
					.join(', ')
			: L.none;

	let mode = $state<'manual' | 'model'>('manual');
	let mask = $state(DEFAULT);
	let history = $state<(Score & { mask: number })[]>([{ mask: DEFAULT, ...scoreOf(DEFAULT) }]);
	let unlocked = $state(false);
	let allSubsets = $state<Score[] | null>(null);
	const stepper = new Stepper({ interval: 1100 });
	$effect(() => () => stepper.pause());

	function toggle(j: number) {
		mask ^= 1 << j;
		if (!history.some((h) => h.mask === mask)) history = [...history, { mask, ...scoreOf(mask) }];
	}
	function reset() {
		stepper.pause();
		mask = DEFAULT;
		history = [{ mask: DEFAULT, ...scoreOf(DEFAULT) }];
		unlocked = false;
		mode = 'manual';
		stepper.seek(0);
	}

	// Entering Algorithm mode: the 512 subsets (cheap) and the animated path.
	$effect(() => {
		if (mode !== 'model') {
			untrack(() => stepper.pause());
			return;
		}
		untrack(() => stepper.load(states.length));
		if (allSubsets) return;
		const id = setTimeout(() => {
			const all: Score[] = [];
			for (let m = 0; m <= FULL; m++) all.push(scoreOf(m));
			allSubsets = all;
		}, 30);
		return () => clearTimeout(id);
	});

	const yours = $derived(scoreOf(mask));
	const cur = $derived(states[Math.min(stepper.index, states.length - 1)]);
	const atEnd = $derived(stepper.index >= states.length - 1);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);

	const board = $derived(
		mode === 'manual'
			? {
					yours: yours.cv,
					yoursLabel: undefined,
					yoursColor: undefined,
					best: pick.cv,
					bestLabel: L.algoBest
				}
			: {
					yours: cur.cv,
					yoursLabel: t(lang, 'fit.current'),
					yoursColor: 'var(--series-2)',
					best: pick.cv,
					bestLabel: L.algoPick
				}
	);

	const testRows = $derived([
		...(mode === 'manual'
			? [{ label: L.testYours, mask, test: testOf(mask) }]
			: [{ label: L.testStep, mask: cur.mask, test: testOf(cur.mask) }]),
		{ label: L.testAlgo, mask: pick.mask, test: testOf(pick.mask) }
	]);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.6, 240), 340)));
	const margin = { top: 12, right: 14, bottom: 44, left: 52 };
	const xTicks = Array.from({ length: P + 1 }, (_, i) => i);
	const maxBar = Math.max(
		...path.flatMap((s) => s.candidates.filter((v) => !Number.isNaN(v))).map(Math.sqrt)
	);
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	</div>

	{#if mode === 'manual'}
		<div class="chipbox" role="group" aria-label={L.features}>
			<span class="label">{L.features}</span>
			<div class="chips">
				{#each LISTING_FEATURES as f, j (f)}
					<button
						type="button"
						class="chip"
						aria-pressed={!!(mask & (1 << j))}
						onclick={() => toggle(j)}>{L.f[f]}</button
					>
				{/each}
			</div>
		</div>
	{:else}
		<PlayControls {stepper} />
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			{#if mode === 'manual'}
				<Chart label={L.chart} height={chartHeight} {margin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear()
							.domain([-0.4, P + 0.4])
							.range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, yMax]).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} label={L.yAxis} grid ticks={5} />
						<AxisX scale={sx} {innerHeight} tickValues={xTicks} label={L.xAxis} />
						{#each history as h (h.mask)}
							{@const now = h.mask === mask}
							<g class="pt" class:now>
								{#if now}
									<rect
										class="halo"
										x={sx(h.k) - 11}
										y={Math.min(sy(h.cv), sy(h.train)) - 11}
										width="22"
										height={Math.abs(sy(h.cv) - sy(h.train)) + 22}
										rx="11"
									/>
								{/if}
								<path class="dia" d="M{sx(h.k)},{sy(h.train) - 6}l6,6l-6,6l-6,-6z">
									<title>{L.legTrain}: {f1(h.train)}</title>
								</path>
								<circle class="dot" cx={sx(h.k)} cy={sy(h.cv)} r="5.5">
									<title>{L.legCv}: {f1(h.cv)}</title>
								</circle>
							</g>
						{/each}
					{/snippet}
				</Chart>
				<ul class="legend">
					<li>
						<svg width="14" height="14" aria-hidden="true"
							><circle cx="7" cy="7" r="5.5" class="dot" /></svg
						>{L.legCv}
					</li>
					<li>
						<svg width="14" height="14" aria-hidden="true"
							><path d="M7,1l6,6l-6,6l-6,-6z" class="dia" /></svg
						>{L.legTrain}
					</li>
					<li>
						<svg width="22" height="14" aria-hidden="true"
							><rect x="1" y="1" width="20" height="12" rx="6" class="halo" /></svg
						>{L.legCurrent}
					</li>
				</ul>
			{:else}
				<Chart label={L.algoChart} height={chartHeight} {margin}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear()
							.domain([-0.4, P + 0.4])
							.range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, yMax]).range([innerHeight, 0])}
						{@const shown = states.slice(0, stepper.index + 1)}
						<AxisY scale={sy} {innerWidth} label={L.yAxis} grid ticks={5} />
						<AxisX scale={sx} {innerHeight} tickValues={xTicks} label={L.xAxis} />
						{#each allSubsets ?? [] as s, i (i)}
							<circle class="cloud" cx={sx(s.k)} cy={sy(s.cv)} r="2.5" />
						{/each}
						<Line
							points={states.map((s) => ({ x: s.k, y: s.train }))}
							xScale={sx}
							yScale={sy}
							color="var(--ink-2)"
							dashed
							width={1}
						/>
						<Line
							points={shown.map((s) => ({ x: s.k, y: s.train }))}
							xScale={sx}
							yScale={sy}
							color="var(--ink-2)"
							dashed
							width={2}
						/>
						<Line
							points={shown.map((s) => ({ x: s.k, y: s.cv }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-2)"
							width={2.5}
						/>
						{#each shown as s (s.k)}
							<circle class="dot algo" cx={sx(s.k)} cy={sy(s.cv)} r="4.5" />
							<path class="dia train" d="M{sx(s.k)},{sy(s.train) - 5}l5,5l-5,5l-5,-5z" />
						{/each}
						<rect
							class="halo"
							x={sx(cur.k) - 11}
							y={Math.min(sy(cur.cv), sy(cur.train)) - 11}
							width="22"
							height={Math.abs(sy(cur.cv) - sy(cur.train)) + 22}
							rx="11"
						/>
						{#if atEnd}
							<circle class="pickring" cx={sx(pick.k)} cy={sy(pick.cv)} r="9" />
						{/if}
					{/snippet}
				</Chart>
				<ul class="legend">
					<li>
						<svg width="22" height="14" aria-hidden="true"
							><path d="M1,7H21" class="lg algo" /><circle
								cx="11"
								cy="7"
								r="4.5"
								class="dot algo"
							/></svg
						>{L.legCv}
					</li>
					<li>
						<svg width="22" height="14" aria-hidden="true"
							><path d="M1,7H21" class="lg train" /><path
								d="M11,2l5,5l-5,5l-5,-5z"
								class="dia train"
							/></svg
						>{L.legTrain}
					</li>
					<li>
						<svg width="14" height="14" aria-hidden="true"
							><circle cx="7" cy="7" r="3" class="cloud" /></svg
						>{L.legAll}
					</li>
				</ul>
			{/if}
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yours={board.yours}
				best={board.best}
				bestLabel={board.bestLabel}
				yoursLabel={board.yoursLabel}
				yoursColor={board.yoursColor}
				showGap={false}
				matchedText=""
				format={f1}
			/>
			{#if mode === 'manual'}
				<p class="note"><strong>{fill(L.subset, { list: names(mask) })}</strong></p>
				<dl class="nums tabular">
					<dt>{L.train}</dt>
					<dd>{f1(yours.train)}</dd>
					<dt>{L.cv}</dt>
					<dd>{f1(yours.cv)}</dd>
				</dl>
				<p class="note">{L.yoursHint}</p>
				<p class="note">{fill(L.tried, { n: history.length })}</p>
			{:else}
				<p class="step" role="status">
					{cur.added < 0
						? L.stepStart
						: fill(L.stepOf, { s: stepper.index, f: L.f[LISTING_FEATURES[cur.added]] })}
				</p>
				<dl class="nums tabular">
					<dt>{L.train}</dt>
					<dd>{f1(cur.train)}</dd>
					<dt>{L.cv}</dt>
					<dd>{f1(cur.cv)}</dd>
				</dl>
				{#if cur.added >= 0}
					<p class="note">{L.stepNote}</p>
					<div class="cands" role="list" aria-label={L.stepNote}>
						{#each LISTING_FEATURES as f, j (f)}
							{@const v = cur.candidates[j]}
							{@const taken = Number.isNaN(v)}
							<div class="cand" role="listitem" class:win={j === cur.added} class:taken>
								<span class="cname">{L.f[f]}</span>
								{#if taken}
									<span class="cval">{L.selectedAlready}</span>
								{:else}
									<span class="cbar"
										><span class="cfill" style:width="{(Math.sqrt(v) / maxBar) * 100}%"
										></span></span
									>
									<span class="cval tabular"
										>{f1(Math.sqrt(v))}{j === cur.added ? ` ✓ ${L.chosen}` : ''}</span
									>
								{/if}
							</div>
						{/each}
					</div>
				{/if}
				<p class="note">
					{atEnd ? fill(L.pickNote, { k: pick.k, list: names(pick.mask) }) : L.pickLater}
				</p>
			{/if}
		</div>
	</div>

	<section class="test" aria-labelledby="test-title">
		<h3 id="test-title">{L.testTitle}</h3>
		{#if !unlocked}
			<p class="note">{L.locked}</p>
		{:else}
			<table class="tabular">
				<thead>
					<tr>
						<th scope="col"></th>
						<th scope="col" class="num">{L.features_n}</th>
						<th scope="col" class="num">{L.cv}</th>
						<th scope="col" class="num">{L.testRmse}</th>
					</tr>
				</thead>
				<tbody>
					{#each testRows as r (r.label)}
						<tr>
							<th scope="row">{r.label}</th>
							<td class="num">{scoreOf(r.mask).k}</td>
							<td class="num">{f1(scoreOf(r.mask).cv)}</td>
							<td class="num"><strong>{f1(r.test)}</strong></td>
						</tr>
					{/each}
				</tbody>
			</table>
			<p class="note">{L.testNote}</p>
		{/if}
		<div class="buttons">
			<Button onclick={() => (unlocked = !unlocked)}>{unlocked ? L.relock : L.unlock}</Button>
		</div>
	</section>
</div>

<PythonPanel
	code={python({
		features: [...LISTING_FEATURES],
		rows: rows.map((r, i) => [...X[i], y[i]]),
		trainSize: LISTING_TRAIN_SIZE,
		yours: colsOf(mode === 'manual' ? mask : cur.mask).map((j) => LISTING_FEATURES[j]),
		k: mode === 'manual' ? pick.k : Math.max(1, cur.k)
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
	.chipbox {
		display: grid;
		gap: 0.4rem;
	}
	.chips {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.chip {
		font: inherit;
		font-size: 0.9rem;
		color: var(--ink);
		background: var(--surface);
		border: 1px solid var(--border);
		border-radius: 999px;
		padding: 0.3rem 0.8rem;
		cursor: pointer;
	}
	.chip:hover {
		border-color: var(--ink-2);
	}
	.chip[aria-pressed='true'] {
		background: color-mix(in srgb, var(--series-3) 22%, var(--surface));
		border-color: var(--series-3);
		font-weight: 600;
	}
	.chip:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.4fr) minmax(250px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.legend {
		list-style: none;
		margin: 0.4rem 0 0;
		padding: 0;
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1.1rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.legend li {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
	.dot {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.dot.algo {
		fill: var(--series-2);
	}
	.dia {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 2;
	}
	.dia.train {
		stroke-width: 1.5;
	}
	.pt:not(.now) {
		opacity: 0.75;
	}
	.halo {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.pickring {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
	}
	.cloud {
		fill: var(--ink-2);
		opacity: 0.25;
	}
	.lg {
		fill: none;
		stroke-width: 2.5;
	}
	.lg.algo {
		stroke: var(--series-2);
	}
	.lg.train {
		stroke: var(--ink-2);
		stroke-dasharray: 4 3;
		stroke-width: 2;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
		min-width: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.step {
		margin: 0;
		font-weight: 600;
	}
	.nums {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.1rem 1rem;
		margin: 0;
		font-size: 0.9rem;
	}
	.nums dt {
		color: var(--ink-2);
	}
	.nums dd {
		margin: 0;
		text-align: right;
		font-weight: 600;
	}
	.cands {
		display: grid;
		gap: 0.2rem;
	}
	.cand {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(0, 0.7fr) auto;
		align-items: center;
		gap: 0.5rem;
		font-size: 0.82rem;
		color: var(--ink);
	}
	.cand.taken {
		color: var(--ink-2);
		grid-template-columns: minmax(0, 1.5fr) auto;
		justify-content: space-between;
	}
	.cbar {
		height: 0.6rem;
		background: color-mix(in srgb, var(--ink) 8%, transparent);
		border-radius: 3px;
		overflow: hidden;
	}
	.cfill {
		display: block;
		height: 100%;
		background: color-mix(in srgb, var(--series-2) 45%, transparent);
	}
	.cand.win .cfill {
		background: var(--series-2);
	}
	.cand.win {
		font-weight: 600;
	}
	.cand.win .cname,
	.cand.win .cval {
		color: var(--series-2-ink);
	}
	.cval {
		text-align: right;
		white-space: nowrap;
	}
	.test {
		border-top: 1px solid var(--border);
		padding-top: 0.8rem;
		display: grid;
		gap: 0.6rem;
		justify-items: start;
	}
	.test h3 {
		margin: 0;
		font-size: 1rem;
	}
	.test table {
		border-collapse: collapse;
		font-size: 0.9rem;
		max-width: 100%;
	}
	.test th,
	.test td {
		padding: 0.2rem 0.8rem 0.2rem 0;
		text-align: left;
		border-bottom: 1px solid var(--border);
	}
	.test .num {
		text-align: right;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
