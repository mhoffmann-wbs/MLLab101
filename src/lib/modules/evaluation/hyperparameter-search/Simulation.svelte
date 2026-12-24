<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { svmDecision } from '#lib/ml/svm.ts';
	import { gridSearch } from '#lib/ml/evaluation.ts';
	import { crescentsTest, crescentsTrain, CRESCENT_BOUNDS } from '#lib/data/crescents.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import { CELLS, CS, cv, GAMMAS, refit as refitCell } from './search.ts';
	import Random from './Random.svelte';

	const BUDGET = 5;

	// 20 cells x 5 folds, scored once (GridSearchCV with StratifiedKFold(5))
	const search = gridSearch(CELLS, (c) => cv(c).scores);
	const BEST = search.best;
	const refit = (i: number) => refitCell(CELLS[i]);

	const text = {
		en: {
			picksLeft: 'Picks left: {n} of {b}',
			hint: 'Open a cell to see its cross-validated accuracy. Every cell costs one pick.',
			hintDone: 'All picks used. Click an opened cell to look at its region again.',
			run: 'Fill the grid',
			again: 'Fill it again',
			xAxis: 'x₁',
			yAxis: 'x₂',
			chart:
				'Scatter plot of 80 training points of two interleaving half moons with the decision region of the selected support vector machine.',
			chartEmpty:
				'Scatter plot of 80 training points of two interleaving half moons. No cell is selected yet, so there is no decision region.',
			gridLabel: 'Grid of C and γ values: each cell is one support vector machine',
			gammaHead: 'γ (how local each point’s influence is)',
			cHead: 'C',
			hidden: 'not opened yet',
			cellLabel: 'C = {c}, γ = {g}: {v}',
			legClass0: 'class 0',
			legClass1: 'class 1',
			legTest: 'test points',
			testToggle: 'Test points',
			on: 'on',
			off: 'off',
			metric: 'CV accuracy',
			yours: 'Your best pick',
			soFar: 'Best cell so far',
			gridBest: 'Grid search',
			noPicks: 'Open a cell to see its score.',
			detail: 'C = {c}, γ = {g}',
			folds: 'Accuracy per fold',
			mean: 'Mean over the folds',
			trainAcc: 'Accuracy on all 80 training points',
			closed: 'Hidden until the grid is filled or you have used all picks.',
			finalTitle: 'The honest last step: the test set',
			finalIntro:
				'Each chosen cell is refitted on all 80 training points and scored on 100 points that took no part in the search.',
			rowYours: 'Your best pick (C = {c}, γ = {g})',
			rowGrid: 'Grid search (C = {c}, γ = {g})',
			cvCol: 'CV',
			testCol: 'Test',
			promise: 'CV promised {cv}, the test set says {test}.',
			gridWins: 'The grid found a better cell than you.',
			youMatch: 'You found the best cell.',
			range: '{lo} to {hi}',
			algoHint:
				'The grid search opens the cells in this order: C row by row, γ from left to right.',
			cur: 'Now fitting: C = {c}, γ = {g}',
			exGrid: 'Grid of 20 cells',
			exRandom: 'Random search',
			scenarioGrid:
				'An RBF support vector machine on two half moons: which of 20 grid cells of C and γ is best?',
			scenarioRandom:
				'The same machine and budget, but the 20 tries may land anywhere in the box instead of on a grid.'
		},
		de: {
			picksLeft: 'Verbleibende Versuche: {n} von {b}',
			hint: 'Öffne eine Zelle, um ihre kreuzvalidierte Genauigkeit zu sehen. Jede Zelle kostet einen Versuch.',
			hintDone:
				'Alle Versuche verbraucht. Klick auf eine geöffnete Zelle, um ihre Region noch einmal anzusehen.',
			run: 'Raster füllen',
			again: 'Noch einmal füllen',
			xAxis: 'x₁',
			yAxis: 'x₂',
			chart:
				'Streudiagramm von 80 Trainingspunkten zweier ineinandergreifender Halbmonde mit der Entscheidungsregion der gewählten Support Vector Machine.',
			chartEmpty:
				'Streudiagramm von 80 Trainingspunkten zweier ineinandergreifender Halbmonde. Noch ist keine Zelle gewählt, daher gibt es keine Entscheidungsregion.',
			gridLabel: 'Raster aus C- und γ-Werten: Jede Zelle ist eine Support Vector Machine',
			gammaHead: 'γ (wie lokal der Einfluss jedes Punkts ist)',
			cHead: 'C',
			hidden: 'noch nicht geöffnet',
			cellLabel: 'C = {c}, γ = {g}: {v}',
			legClass0: 'Klasse 0',
			legClass1: 'Klasse 1',
			legTest: 'Testpunkte',
			testToggle: 'Testpunkte',
			on: 'an',
			off: 'aus',
			metric: 'CV-Genauigkeit',
			yours: 'Dein bester Versuch',
			soFar: 'Beste Zelle bisher',
			gridBest: 'Rastersuche',
			noPicks: 'Öffne eine Zelle, um ihren Wert zu sehen.',
			detail: 'C = {c}, γ = {g}',
			folds: 'Genauigkeit pro Fold',
			mean: 'Mittelwert über die Folds',
			trainAcc: 'Genauigkeit auf allen 80 Trainingspunkten',
			closed: 'Verborgen, bis das Raster gefüllt ist oder du alle Versuche verbraucht hast.',
			finalTitle: 'Der ehrliche letzte Schritt: der Testdatensatz',
			finalIntro:
				'Jede gewählte Zelle wird auf allen 80 Trainingspunkten neu angepasst und an 100 Punkten bewertet, die an der Suche nicht beteiligt waren.',
			rowYours: 'Dein bester Versuch (C = {c}, γ = {g})',
			rowGrid: 'Rastersuche (C = {c}, γ = {g})',
			cvCol: 'CV',
			testCol: 'Test',
			promise: 'Die CV versprach {cv}, der Testdatensatz sagt {test}.',
			gridWins: 'Das Raster hat eine bessere Zelle gefunden als du.',
			youMatch: 'Du hast die beste Zelle gefunden.',
			range: '{lo} bis {hi}',
			algoHint:
				'Die Rastersuche öffnet die Zellen in dieser Reihenfolge: C Zeile für Zeile, γ von links nach rechts.',
			cur: 'Gerade angepasst: C = {c}, γ = {g}',
			exGrid: 'Raster aus 20 Zellen',
			exRandom: 'Zufallssuche',
			scenarioGrid:
				'Eine RBF-Support-Vector-Machine auf zwei Halbmonden: Welche von 20 Rasterzellen aus C und γ ist die beste?',
			scenarioRandom:
				'Dieselbe Maschine und dasselbe Budget, aber die 20 Versuche dürfen irgendwo im Bereich landen statt auf einem Raster.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const num = (v: number) => v.toLocaleString(lang === 'de' ? 'de-DE' : 'en-US');
	const acc = (v: number, d = 3) => fmt(lang, v, d);

	let example = $state<'grid' | 'random'>('grid');
	let randomCode = $state('');
	const exampleOptions = $derived([
		{ value: 'grid' as const, label: L.exGrid },
		{ value: 'random' as const, label: L.exRandom }
	]);
	function setExample(next: 'grid' | 'random') {
		if (next === example) return;
		example = next;
		reset();
		mode = 'manual';
	}

	let mode = $state<'manual' | 'model'>('manual');
	let picks = $state<number[]>([]);
	let selected = $state<number | null>(null);
	let ran = $state(false);
	let inspect = $state<number | null>(null);
	let testPoints = $state<'on' | 'off'>('off');
	const stepper = new Stepper({ interval: 350 });
	// Step i of the algorithm has opened the first i cells
	const STEPS = CELLS.length + 1;

	$effect(() => () => stepper.pause());

	const algoDone = $derived(mode === 'model' && ran && stepper.atEnd);
	const budgetSpent = $derived(picks.length >= BUDGET);
	const final = $derived((mode === 'manual' && budgetSpent) || algoDone);

	/** Cells whose score is visible. */
	const opened = $derived.by(() => {
		if (mode === 'manual') return new Set(budgetSpent ? [...picks, BEST] : picks);
		return new Set(ran ? CELLS.map((_, i) => i).slice(0, stepper.index) : []);
	});
	const shown = $derived.by(() => {
		if (mode === 'manual') return selected;
		if (!ran || stepper.index === 0) return null;
		return stepper.atEnd ? (inspect ?? BEST) : stepper.index - 1;
	});
	const shownRefit = $derived(shown === null ? null : refit(shown));

	const bestOf = (ids: Iterable<number>) => {
		let b: number | null = null;
		for (const i of ids) if (b === null || search.results[i].mean > search.results[b].mean) b = i;
		return b;
	};
	const bestPick = $derived(bestOf(picks));
	const bestOpened = $derived(bestOf(opened));

	function click(i: number) {
		if (mode === 'manual') {
			if (!picks.includes(i)) {
				if (budgetSpent) return;
				picks = [...picks, i];
			}
			selected = i;
		} else if (algoDone) {
			inspect = i;
		}
	}

	function runFit() {
		inspect = null;
		ran = true;
		stepper.load(STEPS);
	}

	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		picks = [];
		selected = null;
		ran = false;
		inspect = null;
		testPoints = 'off';
	}

	const mix = (m: number) => 8 + 47 * Math.min(1, Math.max(0, (m - 0.5) / 0.45));
	const proba = $derived.by(() => {
		const m = shownRefit?.model;
		return (x: number, y: number) => {
			if (!m) return [0.5, 0.5];
			const p = 1 / (1 + Math.exp(-2 * svmDecision(m, [x, y])));
			return [1 - p, p];
		};
	});

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 280), 420)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const onOff = $derived([
		{ value: 'on' as const, label: L.on },
		{ value: 'off' as const, label: L.off }
	]);

	const legendItems = $derived([
		{ label: L.legClass0, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legClass1, color: 'var(--series-2)', kind: 'swatch' as const },
		...(final && testPoints === 'on'
			? [{ label: L.legTest, color: 'var(--ink-2)', kind: 'dot' as const }]
			: [])
	]);

	const cellText = (i: number) =>
		fill(L.cellLabel, {
			c: num(CELLS[i].C),
			g: num(CELLS[i].gamma),
			v: opened.has(i) ? acc(search.results[i].mean) : L.hidden
		});
	const pythonPicks = $derived(picks.map((i) => CELLS[i]));
	const sel = (i: number) => ({ c: num(CELLS[i].C), g: num(CELLS[i].gamma) });

	// Scoreboard values
	const sbYours = $derived(
		mode === 'manual'
			? bestPick === null
				? null
				: search.results[bestPick].mean
			: bestOpened === null
				? null
				: search.results[bestOpened].mean
	);
	const sbBest = $derived(final ? search.results[BEST].mean : null);
</script>

<div class="panel sim">
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={() => example, setExample}
			/>
		</div>
		<p class="note scenario">{example === 'random' ? L.scenarioRandom : L.scenarioGrid}</p>
	</div>
	{#if example === 'random'}
		<Random bind:code={randomCode} />
	{:else}
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>

		<div class="buttons">
			{#if mode === 'model'}
				<Button variant="primary" onclick={runFit}>{ran ? L.again : L.run}</Button>
			{/if}
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			{#if final}
				<div class="field row">
					<span class="label">{L.testToggle}</span>
					<SegmentedControl label={L.testToggle} options={onOff} bind:value={testPoints} />
				</div>
			{/if}
		</div>
		{#if mode === 'model'}<PlayControls {stepper} />{/if}

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={shown === null ? L.chartEmpty : L.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(CRESCENT_BOUNDS[0]).range([0, innerWidth])}
						{@const y = scaleLinear().domain(CRESCENT_BOUNDS[1]).range([innerHeight, 0])}
						{#if shown !== null}
							<DecisionRegion
								probabilities={proba}
								xScale={x}
								yScale={y}
								{innerWidth}
								{innerHeight}
								cells={40}
							/>
						{/if}
						<AxisY scale={y} {innerWidth} label={L.yAxis} ticks={5} format={num} />
						<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={num} />
						{#each crescentsTrain as p, i (i)}
							{#if p.label === 0}
								<circle class="pt c0" cx={x(p.x1)} cy={y(p.x2)} r="4.5" />
							{:else}
								<rect class="pt c1" x={x(p.x1) - 4} y={y(p.x2) - 4} width="8" height="8" />
							{/if}
						{/each}
						{#if final && testPoints === 'on'}
							{#each crescentsTest as p, i (i)}
								{#if p.label === 0}
									<circle class="test c0" cx={x(p.x1)} cy={y(p.x2)} r="3" />
								{:else}
									<rect class="test c1" x={x(p.x1) - 3} y={y(p.x2) - 3} width="6" height="6" />
								{/if}
							{/each}
						{/if}
					{/snippet}
				</Chart>
				<Legend items={legendItems} />
			</div>

			<div class="readout">
				{#if mode === 'manual'}
					<p class="note strong">{fill(L.picksLeft, { n: BUDGET - picks.length, b: BUDGET })}</p>
				{:else if !ran}
					<p class="note">{L.algoHint}</p>
				{:else if !algoDone && stepper.index > 0}
					<p class="note strong">{fill(L.cur, sel(stepper.index - 1))}</p>
				{/if}

				<div class="heat" role="group" aria-label={L.gridLabel}>
					<span class="corner tabular">C ＼ γ</span>
					{#each GAMMAS as g (g)}
						<span class="colhead tabular">{num(g)}</span>
					{/each}
					{#each [...CS].reverse() as C (C)}
						<span class="rowhead tabular">{num(C)}</span>
						{#each GAMMAS as g, gi (g)}
							{@const i = CS.indexOf(C) * GAMMAS.length + gi}
							{@const isOpen = opened.has(i)}
							{@const locked =
								(mode === 'manual' && !isOpen && budgetSpent) || (mode === 'model' && !algoDone)}
							<button
								type="button"
								class="cell tabular"
								class:open={isOpen}
								class:picked={picks.includes(i)}
								class:current={shown === i}
								class:best={final && i === BEST}
								style={isOpen
									? `background: color-mix(in srgb, var(--series-1) ${mix(search.results[i].mean)}%, var(--surface))`
									: ''}
								aria-label={cellText(i)}
								aria-pressed={shown === i}
								disabled={locked}
								onclick={() => click(i)}
							>
								{isOpen ? acc(search.results[i].mean, 2) : '?'}{final && i === BEST ? ' ★' : ''}
							</button>
						{/each}
					{/each}
				</div>
				<p class="axes note">{L.gammaHead} → · C ↑</p>
				{#if mode === 'manual'}
					<p class="note">{budgetSpent ? L.hintDone : L.hint}</p>
				{/if}

				{#if sbYours === null}
					<p class="note">{L.noPicks}</p>
				{:else}
					<Scoreboard
						metric={L.metric}
						higherIsBetter
						yours={sbYours}
						yoursLabel={mode === 'manual' ? L.yours : L.soFar}
						yoursColor={mode === 'manual' ? undefined : 'var(--series-2)'}
						best={sbBest}
						bestLabel={L.gridBest}
						matchedText=""
						format={(v) => acc(v)}
					/>
					{#if !final}<p class="note">{L.closed}</p>{/if}
				{/if}

				{#if shown !== null && opened.has(shown)}
					{@const r = search.results[shown]}
					<div class="detail">
						<p class="eq">{fill(L.detail, sel(shown))}</p>
						<dl class="tabular">
							<dt>{L.folds}</dt>
							<dd>{r.scores.map((s) => acc(s, 2)).join(' · ')}</dd>
							<dt>{L.mean}</dt>
							<dd>{acc(r.mean)} ± {acc(r.std)}</dd>
							<dt>{L.trainAcc}</dt>
							<dd>{acc(shownRefit!.train)}</dd>
						</dl>
					</div>
				{/if}
			</div>
		</div>

		{#if final}
			{@const g = search.results[BEST]}
			<div class="final">
				<h3>{L.finalTitle}</h3>
				<p class="note">{L.finalIntro}</p>
				<table class="tabular">
					<thead>
						<tr
							><th scope="col"></th><th scope="col">{L.cvCol}</th><th scope="col">{L.testCol}</th
							></tr
						>
					</thead>
					<tbody>
						{#if bestPick !== null}
							<tr>
								<th scope="row">{fill(L.rowYours, sel(bestPick))}</th>
								<td>{acc(search.results[bestPick].mean)}</td>
								<td>{acc(refit(bestPick).test)}</td>
							</tr>
						{/if}
						<tr>
							<th scope="row">{fill(L.rowGrid, sel(BEST))}</th>
							<td>{acc(g.mean)}</td>
							<td>{acc(refit(BEST).test)}</td>
						</tr>
					</tbody>
				</table>
				<p class="note strong">
					{fill(L.promise, { cv: acc(g.mean, 2), test: acc(refit(BEST).test, 2) })}
					{#if bestPick !== null}
						{bestPick === BEST || search.results[bestPick].mean >= g.mean ? L.youMatch : L.gridWins}
					{/if}
				</p>
			</div>
		{/if}
	{/if}
</div>

<PythonPanel
	code={example === 'random'
		? randomCode
		: python({
				train: crescentsTrain,
				test: crescentsTest,
				Cs: CS,
				gammas: GAMMAS,
				picks: mode === 'manual' ? pythonPicks : []
			})}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		align-items: end;
	}
	.scenario {
		flex: 1 1 240px;
	}
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.field.row {
		display: flex;
		align-items: center;
		gap: 0.5rem;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.5rem 1rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.3fr) minmax(250px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.pt.c0 {
		fill: var(--series-1);
	}
	.pt.c1 {
		fill: var(--series-2);
	}
	.test {
		fill: none;
		stroke-width: 1.5;
	}
	.test.c0 {
		stroke: var(--series-1);
	}
	.test.c1 {
		stroke: var(--series-2);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
		min-width: 0;
	}
	.heat {
		display: grid;
		grid-template-columns: auto repeat(5, minmax(0, 1fr));
		gap: 4px;
		align-items: stretch;
	}
	.corner,
	.colhead,
	.rowhead {
		font-size: 0.8rem;
		color: var(--ink-2);
		align-self: center;
		text-align: center;
	}
	.rowhead {
		padding-right: 0.3rem;
	}
	.cell {
		font: inherit;
		font-size: 0.85rem;
		min-height: 2.4rem;
		border-radius: 6px;
		border: 1px solid var(--border);
		background: var(--surface);
		color: var(--ink-2);
		cursor: pointer;
		padding: 0.1rem;
	}
	.cell.open {
		color: var(--ink);
	}
	.cell:disabled {
		cursor: default;
	}
	.cell:not(:disabled):hover {
		border-color: var(--ink-2);
	}
	.cell:focus-visible {
		outline: 2px solid var(--ink);
		outline-offset: 2px;
	}
	.cell.picked {
		box-shadow: inset 0 0 0 2px var(--series-3);
	}
	.cell.current {
		border-color: var(--ink);
		border-width: 2px;
		font-weight: 700;
	}
	.cell.best {
		box-shadow: inset 0 0 0 2px var(--series-2);
		font-weight: 700;
	}
	.cell.best.picked {
		box-shadow:
			inset 0 0 0 2px var(--series-2),
			inset 0 0 0 4px var(--series-3);
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.note.strong {
		font-weight: 600;
		color: var(--ink);
	}
	.axes {
		text-align: center;
	}
	.eq {
		font-weight: 700;
		margin: 0 0 0.25rem;
	}
	dl {
		display: grid;
		gap: 0.1rem;
		margin: 0;
		font-size: 0.85rem;
	}
	dt {
		color: var(--ink-2);
	}
	dd {
		margin: 0 0 0.3rem;
		font-weight: 600;
	}
	.final {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.final h3 {
		margin: 0;
		font-size: 1rem;
	}
	table {
		border-collapse: collapse;
		font-size: 0.9rem;
	}
	th,
	td {
		padding: 0.25rem 0.75rem 0.25rem 0;
		text-align: left;
		font-weight: 400;
	}
	thead th {
		color: var(--ink-2);
		text-align: right;
	}
	td {
		text-align: right;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
