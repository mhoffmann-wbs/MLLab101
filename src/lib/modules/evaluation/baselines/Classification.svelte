<!--
	Classification baseline: a rule that never looks at the part. You pick a DummyClassifier
	strategy; the algorithm counts the classes and finds the best strategy for the chosen score.
	The quality model from the threshold module (flag at score ≥ 0.50) is the real model to compare.
-->
<script lang="ts">
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		bestStrategy,
		countsOf,
		drawPredictions,
		DUMMY_STRATEGIES,
		expectedScores,
		flagProbability,
		positiveShare,
		scoresOf,
		type ClassMetric,
		type DummyStrategy
	} from '#lib/ml/baseline.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import { inspections } from '#lib/data/inspections.ts';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonClassification, QUALITY_THRESHOLD } from './python.ts';

	const PER_STEP = 5;
	const COLS = 10;

	const text = {
		en: {
			pythonLabel: 'Python code: classification baseline',
			strategy: 'Your rule',
			metric: 'Score',
			most_frequent: 'Always good',
			constant: 'Always defective',
			uniform: 'Coin flip',
			stratified: 'By share (20 %)',
			accuracy: 'Accuracy',
			balancedAccuracy: 'Balanced accuracy',
			f1: 'F1',
			redraw: 'Draw again',
			scenario:
				'The 100 parts from the threshold module: 80 good, 20 defective. Your rule never sees a part’s defect score.',
			grid: 'Grid of 100 parts: eight rows of good parts, two rows of defective parts. Filled circles are flagged as defective, hollow ones pass.',
			good: 'good (80)',
			bad: 'defective (20)',
			legFlag: 'flagged',
			legPass: 'passed',
			legWaiting: 'not yet counted',
			matrix: 'Confusion matrix',
			actual: 'Actual',
			predicted: 'Predicted',
			flagged: 'flagged',
			notFlagged: 'passed',
			tp: 'defect found',
			fn: 'defect missed',
			fp: 'false alarm',
			tn: 'correctly passed',
			draw: 'This draw: {v}. On average over all draws: {e}.',
			counting:
				'Parts counted: {k} of {n}: {g} good, {b} defective. Share of defective parts: {s}.',
			learned: 'That share is all a DummyClassifier learns. The best rule for {m}: “{s}”, {v}.',
			bestBar: 'Best rule (algorithm)',
			yoursAvg: 'Your rule',
			table: 'Every rule on every score (on average for the random rules)',
			rule: 'Rule',
			model: 'Quality model (score ≥ {t})',
			beat: 'The quality model beats the best rule by {d} on {m}. That margin is what it has learned.',
			modelBar: 'Quality model',
			baseBar: 'Best rule'
		},
		de: {
			pythonLabel: 'Python-Code: Baseline für die Klassifikation',
			strategy: 'Deine Regel',
			metric: 'Bewertung',
			most_frequent: 'Immer gut',
			constant: 'Immer fehlerhaft',
			uniform: 'Münzwurf',
			stratified: 'Nach Anteil (20 %)',
			accuracy: 'Genauigkeit',
			balancedAccuracy: 'Balancierte Genauigkeit',
			f1: 'F1',
			redraw: 'Neu ziehen',
			scenario:
				'Die 100 Teile aus dem Modul zum Schwellenwert: 80 gute, 20 fehlerhafte. Deine Regel sieht den Fehlerwert eines Teils nie.',
			grid: 'Raster aus 100 Teilen: acht Reihen gute Teile, zwei Reihen fehlerhafte Teile. Gefüllte Kreise werden als fehlerhaft markiert, hohle werden durchgelassen.',
			good: 'gut (80)',
			bad: 'fehlerhaft (20)',
			legFlag: 'markiert',
			legPass: 'durchgelassen',
			legWaiting: 'noch nicht gezählt',
			matrix: 'Konfusionsmatrix',
			actual: 'Tatsächlich',
			predicted: 'Vorhergesagt',
			flagged: 'markiert',
			notFlagged: 'durchgelassen',
			tp: 'Fehler gefunden',
			fn: 'Fehler übersehen',
			fp: 'Fehlalarm',
			tn: 'richtig durchgelassen',
			draw: 'Diese Ziehung: {v}. Im Mittel über alle Ziehungen: {e}.',
			counting:
				'Gezählte Teile: {k} von {n}: {g} gute, {b} fehlerhafte. Anteil fehlerhafter Teile: {s}.',
			learned:
				'Dieser Anteil ist alles, was ein DummyClassifier lernt. Die beste Regel für {m}: „{s}“, {v}.',
			bestBar: 'Beste Regel (Algorithmus)',
			yoursAvg: 'Deine Regel',
			table: 'Jede Regel bei jeder Bewertung (bei den zufälligen Regeln im Mittel)',
			rule: 'Regel',
			model: 'Qualitätsmodell (Wert ≥ {t})',
			beat: 'Das Qualitätsmodell schlägt die beste Regel bei {m} um {d}. Dieser Abstand ist das, was es gelernt hat.',
			modelBar: 'Qualitätsmodell',
			baseBar: 'Beste Regel'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const parts = inspections();
	const y = parts.map((p) => p.label);
	const nPos = y.filter((v) => v === 1).length;
	const nNeg = y.length - nPos;
	const prior = positiveShare(y);
	const METRICS: ClassMetric[] = ['accuracy', 'balancedAccuracy', 'f1'];
	const modelScores = scoresOf(
		countsOf(
			y,
			parts.map((p) => (p.score >= QUALITY_THRESHOLD ? 1 : 0))
		)
	);
	const expected = Object.fromEntries(
		DUMMY_STRATEGIES.map((s) => [s, expectedScores(nPos, nNeg, flagProbability(s, prior))])
	) as Record<DummyStrategy, ReturnType<typeof expectedScores>>;

	// Grid position of each part: good parts fill rows 0–7, defective parts rows 8–9, in list order
	const cells = (() => {
		let g = 0;
		let b = 0;
		return parts.map((p) => {
			const k = p.label === 1 ? nNeg + b++ : g++;
			return { row: Math.floor(k / COLS), col: k % COLS };
		});
	})();

	let mode = $state<'manual' | 'model'>('manual');
	let strategy = $state<DummyStrategy>('uniform');
	let metric = $state<ClassMetric>('accuracy');
	let seed = $state(1);
	let fitted = $state(false);
	const stepper = new Stepper({ interval: 140 });
	$effect(() => () => stepper.pause());

	const random = $derived(strategy === 'uniform' || strategy === 'stratified');
	const yourPred = $derived(
		drawPredictions(parts.length, flagProbability(strategy, prior), createRng(seed))
	);
	const best = $derived(bestStrategy(nPos, nNeg, metric));
	const bestPred = $derived(
		drawPredictions(parts.length, flagProbability(best.strategy, prior), createRng(seed))
	);
	const counted = $derived(
		mode === 'model' && fitted ? Math.min(parts.length, stepper.index * PER_STEP) : parts.length
	);
	const finished = $derived(mode === 'model' && fitted && counted === parts.length);
	const shownPred = $derived(mode === 'model' ? (finished ? bestPred : null) : yourPred);
	const counts = $derived(shownPred ? countsOf(y, shownPred) : null);
	const drawScore = $derived(counts ? scoresOf(counts)[metric] : 0);
	const tally = $derived.by(() => {
		let b = 0;
		for (let i = 0; i < counted; i++) b += y[i];
		return { g: counted - b, b };
	});

	function runFit() {
		fitted = true;
		stepper.load(parts.length / PER_STEP + 1);
	}
	function setMode(next: 'manual' | 'model') {
		mode = next;
		if (next === 'manual') {
			stepper.pause();
			fitted = false;
			stepper.load(0, { play: false });
		}
	}
	function reset() {
		strategy = 'uniform';
		metric = 'accuracy';
		seed = 1;
		stepper.pause();
		fitted = false;
		stepper.load(0, { play: false });
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const strategyOptions = $derived(DUMMY_STRATEGIES.map((s) => ({ value: s, label: L[s] })));
	const metricOptions = $derived(METRICS.map((m) => ({ value: m, label: L[m] })));
	const f3 = (v: number) => fmt(lang, v, 3);
	const flagColor = $derived(mode === 'model' ? 'var(--series-2)' : 'var(--series-3)');
	const R = 7;
	const GAP = 20;
	const LABEL_W = 92;
	const rowY = (row: number) => 14 + row * GAP + (row >= nNeg / COLS ? 12 : 0);
</script>

<div class="panel sim">
	<p class="note">{L.scenario}</p>
	<div class="row">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl
				label={t(lang, 'fit.mode')}
				options={modeOptions}
				bind:value={() => mode, setMode}
			/>
		</div>
		<div class="field">
			<span class="label">{L.metric}</span>
			<SegmentedControl label={L.metric} options={metricOptions} bind:value={metric} />
		</div>
	</div>
	{#if mode === 'manual'}
		<div class="row">
			<div class="field">
				<span class="label">{L.strategy}</span>
				<SegmentedControl label={L.strategy} options={strategyOptions} bind:value={strategy} />
			</div>
			{#if random}
				<Button onclick={() => seed++}>{L.redraw}</Button>
			{/if}
		</div>
	{:else}
		<div class="buttons">
			<Button variant="primary" onclick={runFit}>{t(lang, 'fit.run')}</Button>
		</div>
		<PlayControls {stepper} />
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot">
			<svg
				class="grid"
				viewBox="0 0 {LABEL_W + COLS * GAP + 4} {rowY(9) + 14}"
				role="img"
				aria-label={L.grid}
			>
				<text class="rowlabel" x="0" y={rowY(0) + 4}>{L.good}</text>
				<text class="rowlabel" x="0" y={rowY(8) + 4}>{L.bad}</text>
				{#each cells as c, i (i)}
					{@const flagged = shownPred?.[i] === 1}
					<circle
						class="part"
						class:waiting={i >= counted}
						cx={LABEL_W + c.col * GAP + GAP / 2}
						cy={rowY(c.row)}
						r={R}
						style:fill={flagged ? flagColor : 'transparent'}
						style:stroke={shownPred ? flagColor : 'var(--ink-2)'}
					/>
				{/each}
			</svg>
			<ul class="legend">
				<li><span class="dot" style:background={flagColor}></span>{L.legFlag}</li>
				<li><span class="dot hollow" style:border-color={flagColor}></span>{L.legPass}</li>
				{#if mode === 'model' && !finished}
					<li><span class="dot hollow faded"></span>{L.legWaiting}</li>
				{/if}
			</ul>
			{#if counts}
				<table class="cm tabular">
					<caption>{L.matrix}</caption>
					<thead>
						<tr>
							<td class="corner"></td>
							<th scope="col">{L.flagged}</th>
							<th scope="col">{L.notFlagged}</th>
						</tr>
					</thead>
					<tbody>
						<tr>
							<th scope="row">{L.bad}</th>
							<td class="ok"><strong>{counts.tp}</strong><span>{L.tp}</span></td>
							<td class="err"><strong>{counts.fn}</strong><span>{L.fn}</span></td>
						</tr>
						<tr>
							<th scope="row">{L.good}</th>
							<td class="err"><strong>{counts.fp}</strong><span>{L.fp}</span></td>
							<td class="ok"><strong>{counts.tn}</strong><span>{L.tn}</span></td>
						</tr>
					</tbody>
				</table>
			{/if}
		</div>

		<div class="readout">
			{#if mode === 'manual'}
				<Scoreboard
					metric={L[metric]}
					yoursLabel={L.yoursAvg}
					yours={expected[strategy][metric]}
					best={best.score}
					bestLabel={L.bestBar}
					format={f3}
					higherIsBetter
				/>
				{#if random}
					<p class="note">
						{fill(L.draw, { v: f3(drawScore), e: f3(expected[strategy][metric]) })}
					</p>
				{/if}
			{:else if fitted}
				<p class="note">
					{fill(L.counting, {
						k: counted,
						n: parts.length,
						g: tally.g,
						b: tally.b,
						s: fmt(lang, counted ? tally.b / counted : 0, 2)
					})}
				</p>
				{#if finished}
					<p class="eq">
						{fill(L.learned, { m: L[metric], s: L[best.strategy], v: f3(best.score) })}
					</p>
					<Scoreboard
						metric={L[metric]}
						yoursLabel={L.modelBar}
						yoursColor="var(--series-7)"
						yours={modelScores[metric]}
						best={best.score}
						bestLabel={L.baseBar}
						format={f3}
						higherIsBetter
						matchedText=""
						showGap={false}
					/>
					<p class="note">
						{fill(L.beat, { d: f3(modelScores[metric] - best.score), m: L[metric] })}
					</p>
				{/if}
			{/if}
			{#if mode === 'manual' || finished}
				<table class="scores tabular">
					<caption>{L.table}</caption>
					<thead>
						<tr>
							<th scope="col">{L.rule}</th>
							{#each METRICS as m (m)}
								<th scope="col" class:goal={m === metric}>{L[m]}</th>
							{/each}
						</tr>
					</thead>
					<tbody>
						{#each DUMMY_STRATEGIES as s (s)}
							<tr class:mine={mode === 'manual' && s === strategy}>
								<th scope="row">{L[s]}</th>
								{#each METRICS as m (m)}
									{@const top = bestStrategy(nPos, nNeg, m).score}
									<td class:goal={m === metric} class:top={Math.abs(expected[s][m] - top) < 1e-9}
										>{f3(expected[s][m])}</td
									>
								{/each}
							</tr>
						{/each}
						<tr class="model">
							<th scope="row">{fill(L.model, { t: fmt(lang, QUALITY_THRESHOLD, 2) })}</th>
							{#each METRICS as m (m)}
								<td class:goal={m === metric}>{f3(modelScores[m])}</td>
							{/each}
						</tr>
					</tbody>
				</table>
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={pythonClassification({
		labels: y,
		scores: parts.map((p) => p.score),
		strategy,
		metric
	})}
	label={L.pythonLabel}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.row {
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
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.2fr) minmax(240px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
		display: grid;
		gap: 0.75rem;
	}
	.grid {
		width: 100%;
		max-width: 520px;
		height: auto;
	}
	.rowlabel {
		font-size: 11px;
		fill: var(--ink-2);
	}
	.part {
		stroke-width: 1.8;
		transition: opacity 0.15s;
	}
	.part.waiting {
		opacity: 0.2;
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1rem;
		list-style: none;
		margin: 0;
		padding: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.legend li {
		display: flex;
		align-items: center;
		gap: 0.35rem;
	}
	.dot {
		display: inline-block;
		width: 11px;
		height: 11px;
		border-radius: 50%;
		box-sizing: border-box;
	}
	.dot.hollow {
		background: transparent;
		border: 2px solid var(--ink-2);
	}
	.dot.faded {
		opacity: 0.3;
	}
	.cm {
		width: 100%;
		max-width: 420px;
		border-collapse: separate;
		border-spacing: 3px;
		font-size: 0.85rem;
	}
	caption {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
	}
	.cm th {
		font-weight: 600;
		color: var(--ink-2);
		text-align: center;
		padding: 0.2rem 0.3rem;
	}
	.cm th[scope='row'] {
		text-align: left;
		width: 7rem;
	}
	.cm td {
		text-align: center;
		padding: 0.4rem 0.3rem;
		border-radius: 6px;
		color: var(--ink);
	}
	.cm td.corner {
		padding: 0;
	}
	.cm td strong {
		display: block;
		font-size: 1.3rem;
		line-height: 1.2;
	}
	.cm td span {
		font-size: 0.75rem;
		color: var(--ink-2);
	}
	.cm td.ok {
		background: color-mix(in srgb, var(--series-1) 16%, transparent);
	}
	.cm td.err {
		background: color-mix(in srgb, var(--critical) 14%, transparent);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
		min-width: 0;
	}
	.scores {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.82rem;
	}
	.scores th,
	.scores td {
		padding: 0.25rem 0.3rem;
		text-align: right;
		border-bottom: 1px solid var(--border);
	}
	.scores th[scope='row'],
	.scores thead th:first-child {
		text-align: left;
		font-weight: 400;
	}
	.scores thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	.scores .goal {
		background: color-mix(in srgb, var(--series-2) 8%, transparent);
	}
	.scores td.top {
		font-weight: 700;
	}
	.scores tr.mine th {
		font-weight: 700;
	}
	.scores tr.model th,
	.scores tr.model td {
		border-top: 2px solid color-mix(in srgb, var(--ink) 25%, transparent);
	}
	.eq {
		font-weight: 700;
		margin: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
