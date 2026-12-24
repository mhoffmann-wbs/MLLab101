<!--
	Second example of the hyperparameter-search module: random search with the same budget as the
	grid. You try five points anywhere in the (γ, C) box; the algorithm draws 20 log-uniform points
	and is compared with the 20 grid cells.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { svmDecision } from '#lib/ml/svm.ts';
	import { hitProbability, randomSearchCandidates } from '#lib/ml/evaluation.ts';
	import { createRng, randomSeed } from '#lib/ml/rng.ts';
	import { crescentsTest, crescentsTrain, CRESCENT_BOUNDS } from '#lib/data/crescents.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { bestIndex, CELLS, CS, cv, GAMMAS, RANGES, refit, type Cell } from './search.ts';
	import { pythonRandom } from './python.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	const BUDGET = 5;
	const N_DRAWS = 20;
	const START_SEED = 12;
	/** Landscape resolution: N × N cells over the box, in log space. */
	const N = 24;
	/** "Good" means at most 6 of the 80 training points wrong in CV. */
	const GOOD = 0.925;
	const LOG_C: [number, number] = [-1, 2];
	const LOG_G: [number, number] = [-1, 1];
	const GRID_BEST = bestIndex(CELLS)!;
	const gridBest = CELLS[GRID_BEST];

	const text = {
		en: {
			picksLeft: 'Picks left: {n} of {b}',
			hint: 'Drag the cross (or focus it and use the arrow keys) to any C and γ, then try it. Every try costs one pick.',
			hintDone: 'All picks used. Click one of your picks to look at its region again.',
			tryIt: 'Try C = {c}, γ = {g}',
			run: 'Draw 20 at random',
			again: 'New draw',
			seed: 'Seed {s}',
			xAxis: 'γ (log scale)',
			yAxis: 'C (log scale)',
			chart:
				'Map of the hyperparameters: γ on the horizontal axis, C on the vertical axis, both on log scales. Dots are the machines tried so far; at the end the shading shows the cross-validated accuracy everywhere.',
			probe: 'Cross at C = {c}, γ = {g}. Use the arrow keys to move it.',
			moons: 'The 80 training points with the decision region of the selected machine.',
			moonsEmpty: 'The 80 training points. No machine is selected yet.',
			proj: 'Cross-validated accuracy of every machine tried, against γ.',
			projTitle: 'What each search learns about γ',
			distinct: 'Different values of γ tried: grid {g}, {who} {r}.',
			whoRandom: 'random search',
			whoYou: 'you',
			legGrid: 'grid cells',
			legRandom: 'random draws',
			legYou: 'your picks',
			legShade: 'darker = higher CV accuracy',
			legClass0: 'class 0',
			legClass1: 'class 1',
			metric: 'CV accuracy',
			yours: 'Your best pick',
			soFar: 'Random search so far',
			randomLabel: 'Random search (20 draws)',
			gridLabel: 'Grid search (20 cells)',
			tie: 'A tie with the grid.',
			noPicks: 'Try a point to see its score.',
			closed: 'Hidden until you have used all picks.',
			algoHint:
				'The random search draws C and γ independently and uniformly on a log scale, from the same box the grid covers: C from 0.1 to 100, γ from 0.1 to 10.',
			cur: 'Draw {i} of {n}: C = {c}, γ = {g}',
			detail: 'C = {c}, γ = {g}',
			folds: 'Accuracy per fold',
			mean: 'Mean over the folds',
			trainAcc: 'Accuracy on all 80 training points',
			finalTitle: 'Same budget, and the test set',
			finalIntro:
				'Each winner is refitted on all 80 training points and scored on the 100 test points that took no part in the search.',
			rowYours: 'Your best pick',
			rowRandom: 'Random search, draw {i} (seed {s})',
			rowGrid: 'Grid search',
			colC: 'C',
			colG: 'γ',
			colCv: 'CV',
			colTest: 'Test',
			chance:
				'{q} of the box reaches a CV accuracy of at least {good}. 20 random draws land there at least once with probability 1 − (1 − {qd})²⁰ = {p}.',
			chanceBest:
				'Matching the grid’s {best} is rarer: {q} of the box, so 20 draws manage it with probability {p}.',
			computing: 'Scanning the whole box for the shading …',
			cells: 'Your picks',
			pickLabel: 'C = {c}, γ = {g}: {v}'
		},
		de: {
			picksLeft: 'Verbleibende Versuche: {n} von {b}',
			hint: 'Zieh das Kreuz (oder fokussiere es und nutze die Pfeiltasten) auf ein beliebiges C und γ und probiere es dann aus. Jeder Versuch kostet einen deiner Versuche.',
			hintDone:
				'Alle Versuche verbraucht. Klick auf einen deiner Versuche, um seine Region noch einmal anzusehen.',
			tryIt: 'C = {c}, γ = {g} ausprobieren',
			run: '20 zufällig ziehen',
			again: 'Neu ziehen',
			seed: 'Seed {s}',
			xAxis: 'γ (logarithmisch)',
			yAxis: 'C (logarithmisch)',
			chart:
				'Karte der Hyperparameter: γ auf der waagerechten, C auf der senkrechten Achse, beide logarithmisch. Punkte sind die bisher ausprobierten Maschinen; am Ende zeigt die Schattierung überall die kreuzvalidierte Genauigkeit.',
			probe: 'Kreuz bei C = {c}, γ = {g}. Mit den Pfeiltasten verschieben.',
			moons: 'Die 80 Trainingspunkte mit der Entscheidungsregion der gewählten Maschine.',
			moonsEmpty: 'Die 80 Trainingspunkte. Noch ist keine Maschine gewählt.',
			proj: 'Kreuzvalidierte Genauigkeit jeder ausprobierten Maschine, aufgetragen gegen γ.',
			projTitle: 'Was jede Suche über γ erfährt',
			distinct: 'Verschiedene Werte von γ ausprobiert: Raster {g}, {who} {r}.',
			whoRandom: 'Zufallssuche',
			whoYou: 'du',
			legGrid: 'Rasterzellen',
			legRandom: 'zufällige Ziehungen',
			legYou: 'deine Versuche',
			legShade: 'dunkler = höhere CV-Genauigkeit',
			legClass0: 'Klasse 0',
			legClass1: 'Klasse 1',
			metric: 'CV-Genauigkeit',
			yours: 'Dein bester Versuch',
			soFar: 'Zufallssuche bisher',
			randomLabel: 'Zufallssuche (20 Ziehungen)',
			gridLabel: 'Rastersuche (20 Zellen)',
			tie: 'Gleichstand mit dem Raster.',
			noPicks: 'Probiere einen Punkt aus, um seinen Wert zu sehen.',
			closed: 'Verborgen, bis du alle Versuche verbraucht hast.',
			algoHint:
				'Die Zufallssuche zieht C und γ unabhängig voneinander, gleichverteilt auf logarithmischer Skala, aus demselben Bereich, den das Raster abdeckt: C von 0,1 bis 100, γ von 0,1 bis 10.',
			cur: 'Ziehung {i} von {n}: C = {c}, γ = {g}',
			detail: 'C = {c}, γ = {g}',
			folds: 'Genauigkeit pro Fold',
			mean: 'Mittelwert über die Folds',
			trainAcc: 'Genauigkeit auf allen 80 Trainingspunkten',
			finalTitle: 'Gleiches Budget, und der Testdatensatz',
			finalIntro:
				'Jeder Gewinner wird auf allen 80 Trainingspunkten neu angepasst und an den 100 Testpunkten bewertet, die an der Suche nicht beteiligt waren.',
			rowYours: 'Dein bester Versuch',
			rowRandom: 'Zufallssuche, Ziehung {i} (Seed {s})',
			rowGrid: 'Rastersuche',
			colC: 'C',
			colG: 'γ',
			colCv: 'CV',
			colTest: 'Test',
			chance:
				'{q} des Bereichs erreichen eine CV-Genauigkeit von mindestens {good}. 20 zufällige Ziehungen landen dort mindestens einmal mit Wahrscheinlichkeit 1 − (1 − {qd})²⁰ = {p}.',
			chanceBest:
				'Die {best} des Rasters zu erreichen ist seltener: {q} des Bereichs, also gelingt es 20 Ziehungen mit Wahrscheinlichkeit {p}.',
			computing: 'Der ganze Bereich wird für die Schattierung abgetastet …',
			cells: 'Deine Versuche',
			pickLabel: 'C = {c}, γ = {g}: {v}'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const num = (v: number) => v.toLocaleString(lang === 'de' ? 'de-DE' : 'en-US');
	const acc = (v: number, d = 3) => fmt(lang, v, d);
	const pct = (v: number) => `${fmt(lang, 100 * v, 0)} %`;
	const sel = (c: Cell) => ({ c: num(c.C), g: num(c.gamma) });

	const sig3 = (v: number) => Number(v.toPrecision(3));
	const cellAt = (lc: number, lg: number): Cell => ({ C: sig3(10 ** lc), gamma: sig3(10 ** lg) });

	let mode = $state<'manual' | 'model'>('manual');
	let probe = $state<Point>({ x: -0.5, y: 1.5 });
	const probeCell = $derived(cellAt(probe.y, probe.x));
	let picks = $state<Cell[]>([]);
	let selected = $state<number | null>(null);
	let seed = $state(START_SEED);
	let ran = $state(false);
	const draws = $derived(randomSearchCandidates(createRng(seed), N_DRAWS, RANGES));
	const stepper = new Stepper({ interval: 350 });

	$effect(() => () => stepper.pause());

	// The CV landscape over the whole box, one row of C per frame so the page stays responsive
	let land = $state<number[][]>([]);
	$effect(() => {
		let i = 0;
		let handle = 0;
		const rows: number[][] = [];
		const tick = () => {
			const lc = LOG_C[0] + ((LOG_C[1] - LOG_C[0]) * (i + 0.5)) / N;
			rows.push(
				Array.from({ length: N }, (_, j) => {
					const lg = LOG_G[0] + ((LOG_G[1] - LOG_G[0]) * (j + 0.5)) / N;
					return cv(cellAt(lc, lg)).mean;
				})
			);
			land = [...rows];
			if (++i < N) handle = requestAnimationFrame(tick);
		};
		handle = requestAnimationFrame(tick);
		return () => cancelAnimationFrame(handle);
	});
	const landReady = $derived(land.length === N);
	const share = (min: number) => land.flat().filter((v) => v >= min - 1e-9).length / (N * N);

	const budgetSpent = $derived(picks.length >= BUDGET);
	const algoDone = $derived(mode === 'model' && ran && stepper.atEnd);
	const final = $derived((mode === 'manual' && budgetSpent) || algoDone);

	const visibleDraws = $derived(mode === 'model' && ran ? draws.slice(0, stepper.index) : []);
	const bestDraw = $derived(bestIndex(draws)!);
	const bestSoFar = $derived(bestIndex(visibleDraws));
	const bestPick = $derived(bestIndex(picks));

	const shown = $derived.by((): Cell | null => {
		if (mode === 'manual') return selected === null ? null : picks[selected];
		if (!ran || stepper.index === 0) return null;
		return stepper.atEnd ? draws[bestDraw] : draws[stepper.index - 1];
	});
	const shownRefit = $derived(shown ? refit(shown) : null);
	const showGrid = $derived(mode === 'model' || final);

	function tryProbe() {
		if (budgetSpent) return;
		const c = probeCell;
		const at = picks.findIndex((p) => p.C === c.C && p.gamma === c.gamma);
		if (at >= 0) {
			selected = at;
			return;
		}
		picks = [...picks, c];
		selected = picks.length - 1;
	}

	function runFit() {
		if (ran) seed = randomSeed();
		ran = true;
		stepper.load(N_DRAWS + 1);
	}

	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		picks = [];
		selected = null;
		ran = false;
		seed = START_SEED;
		probe = { x: -0.5, y: 1.5 };
	}

	function setMode(next: 'manual' | 'model') {
		if (next === mode) return;
		mode = next;
		stepper.pause();
	}

	const mixLand = (m: number) => 4 + 56 * Math.min(1, Math.max(0, (m - 0.8) / 0.15));
	const proba = $derived.by(() => {
		const m = shownRefit?.model;
		return (x: number, y: number) => {
			if (!m) return [0.5, 0.5];
			const p = 1 / (1 + Math.exp(-2 * svmDecision(m, [x, y])));
			return [1 - p, p];
		};
	});

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 280), 420)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);

	const legendItems = $derived([
		...(showGrid ? [{ label: L.legGrid, color: 'var(--ink-2)', kind: 'ring' as const }] : []),
		...(mode === 'model'
			? [{ label: L.legRandom, color: 'var(--series-2)', kind: 'dot' as const }]
			: [{ label: L.legYou, color: 'var(--series-3)', kind: 'dot' as const }]),
		...(final && landReady
			? [{ label: L.legShade, color: 'var(--series-1)', kind: 'swatch' as const }]
			: [])
	]);
	const moonLegend = $derived([
		{ label: L.legClass0, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legClass1, color: 'var(--series-2)', kind: 'swatch' as const }
	]);

	// Points on the γ projection
	const tried = $derived(mode === 'model' ? visibleDraws : picks);
	const distinctGammas = $derived(new Set(tried.map((c) => c.gamma)).size);

	const sbYours = $derived.by(() => {
		if (mode === 'manual') return bestPick === null ? null : cv(picks[bestPick]).mean;
		return bestSoFar === null ? null : cv(visibleDraws[bestSoFar]).mean;
	});
	const sbBest = $derived(
		mode === 'manual' ? (final ? cv(draws[bestDraw]).mean : null) : cv(gridBest).mean
	);

	$effect(() => {
		code = pythonRandom({
			train: crescentsTrain,
			test: crescentsTest,
			Cs: CS,
			gammas: GAMMAS,
			seed,
			draws,
			picks: mode === 'manual' ? picks : [],
			n: N,
			good: GOOD
		});
	});
</script>

<div class="field">
	<span class="label">{t(lang, 'fit.mode')}</span>
	<SegmentedControl
		label={t(lang, 'fit.mode')}
		options={modeOptions}
		bind:value={() => mode, setMode}
	/>
</div>

<div class="buttons">
	{#if mode === 'manual'}
		{#if !budgetSpent}
			<Button variant="primary" onclick={tryProbe}>{fill(L.tryIt, sel(probeCell))}</Button>
		{/if}
	{:else}
		<Button variant="primary" onclick={runFit}>{ran ? L.again : L.run}</Button>
		{#if ran}<span class="note tabular">{fill(L.seed, { s: seed })}</span>{/if}
	{/if}
	<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
</div>
{#if mode === 'model'}<PlayControls {stepper} />{/if}

<div class="main">
	<div class="plot" bind:clientWidth={boxWidth}>
		<Chart label={L.chart} height={chartHeight}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain(LOG_G).range([0, innerWidth])}
				{@const y = scaleLinear().domain(LOG_C).range([innerHeight, 0])}
				{#if final}
					{#each land as row, i (i)}
						{#each row as v, j (j)}
							{@const x0 = x(LOG_G[0] + ((LOG_G[1] - LOG_G[0]) * j) / N)}
							{@const x1 = x(LOG_G[0] + ((LOG_G[1] - LOG_G[0]) * (j + 1)) / N)}
							{@const y0 = y(LOG_C[0] + ((LOG_C[1] - LOG_C[0]) * (i + 1)) / N)}
							{@const y1 = y(LOG_C[0] + ((LOG_C[1] - LOG_C[0]) * i) / N)}
							<rect
								x={x0}
								y={y0}
								width={x1 - x0 + 0.5}
								height={y1 - y0 + 0.5}
								style={`fill: color-mix(in srgb, var(--series-1) ${mixLand(v)}%, var(--surface))`}
							/>
						{/each}
					{/each}
				{/if}
				<AxisY
					scale={y}
					{innerWidth}
					label={L.yAxis}
					tickValues={[-1, 0, 1, 2]}
					format={(v) => num(10 ** v)}
				/>
				<AxisX
					scale={x}
					{innerHeight}
					label={L.xAxis}
					tickValues={[-1, -0.5, 0, 0.5, 1]}
					format={(v) => num(sig3(10 ** v))}
				/>
				{#if showGrid}
					{#each CELLS as c, i (i)}
						<circle
							class="grid"
							class:gbest={final && i === GRID_BEST}
							cx={x(Math.log10(c.gamma))}
							cy={y(Math.log10(c.C))}
							r={final && i === GRID_BEST ? 7 : 5}
						/>
					{/each}
				{/if}
				{#if mode === 'model'}
					{#each visibleDraws as c, i (i)}
						<circle
							class="draw"
							class:cur={!stepper.atEnd && i === stepper.index - 1}
							class:win={i === bestSoFar}
							cx={x(Math.log10(c.gamma))}
							cy={y(Math.log10(c.C))}
							r={i === bestSoFar ? 7 : 5}
						/>
					{/each}
				{:else}
					{#each picks as c, i (i)}
						<circle
							class="mine"
							class:win={final && i === bestPick}
							class:cur={i === selected}
							cx={x(Math.log10(c.gamma))}
							cy={y(Math.log10(c.C))}
							r={i === selected ? 7 : 5}
						/>
					{/each}
					{#if !budgetSpent}
						<g class="cross" aria-hidden="true">
							<line x1={x(probe.x) - 10} x2={x(probe.x) + 10} y1={y(probe.y)} y2={y(probe.y)} />
							<line x1={x(probe.x)} x2={x(probe.x)} y1={y(probe.y) - 10} y2={y(probe.y) + 10} />
						</g>
						<DraggablePoints
							bind:points={() => [probe], (ps) => (probe = ps[0])}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							stepX={0.05}
							stepY={0.05}
							radius={7}
							color="var(--series-3)"
							describe={() => fill(L.probe, sel(probeCell))}
						/>
					{/if}
				{/if}
			{/snippet}
		</Chart>
		<Legend items={legendItems} />
		{#if final && !landReady}<p class="note">{L.computing}</p>{/if}
	</div>

	<div class="readout">
		{#if mode === 'manual'}
			<p class="note strong">{fill(L.picksLeft, { n: BUDGET - picks.length, b: BUDGET })}</p>
			<p class="note">{budgetSpent ? L.hintDone : L.hint}</p>
			{#if picks.length}
				<div class="picks" role="group" aria-label={L.cells}>
					{#each picks as c, i (i)}
						<button
							type="button"
							class="pick tabular"
							class:on={i === selected}
							aria-pressed={i === selected}
							onclick={() => (selected = i)}
						>
							{fill(L.pickLabel, { ...sel(c), v: acc(cv(c).mean) })}
						</button>
					{/each}
				</div>
			{/if}
		{:else if !ran}
			<p class="note">{L.algoHint}</p>
		{:else if !stepper.atEnd && stepper.index > 0}
			<p class="note strong">
				{fill(L.cur, { i: stepper.index, n: N_DRAWS, ...sel(draws[stepper.index - 1]) })}
			</p>
		{/if}

		{#if sbYours === null}
			{#if mode === 'manual'}<p class="note">{L.noPicks}</p>{/if}
		{:else}
			<Scoreboard
				metric={L.metric}
				higherIsBetter
				yours={sbYours}
				yoursLabel={mode === 'manual' ? L.yours : L.soFar}
				yoursColor={mode === 'manual' ? undefined : 'var(--series-2)'}
				best={sbBest}
				bestLabel={mode === 'manual' ? L.randomLabel : L.gridLabel}
				matchedText={mode === 'manual' ? undefined : L.tie}
				format={(v) => acc(v)}
			/>
			{#if mode === 'manual' && !final}<p class="note">{L.closed}</p>{/if}
		{/if}

		{#if shown}
			{@const r = cv(shown)}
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

		<div class="moons">
			<Chart
				label={shown ? L.moons : L.moonsEmpty}
				height={190}
				margin={{ top: 6, right: 6, bottom: 6, left: 6 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(CRESCENT_BOUNDS[0]).range([0, innerWidth])}
					{@const y = scaleLinear().domain(CRESCENT_BOUNDS[1]).range([innerHeight, 0])}
					{#if shown}
						<DecisionRegion
							probabilities={proba}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							cells={32}
						/>
					{/if}
					{#each crescentsTrain as p, i (i)}
						{#if p.label === 0}
							<circle class="pt c0" cx={x(p.x1)} cy={y(p.x2)} r="3.5" />
						{:else}
							<rect class="pt c1" x={x(p.x1) - 3} y={y(p.x2) - 3} width="6" height="6" />
						{/if}
					{/each}
				{/snippet}
			</Chart>
			<Legend items={moonLegend} />
		</div>
	</div>
</div>

<div class="proj">
	<h3>{L.projTitle}</h3>
	<Chart label={L.proj} height={200} margin={{ top: 10, right: 16, bottom: 44, left: 52 }}>
		{#snippet children({ innerWidth, innerHeight })}
			{@const x = scaleLinear().domain(LOG_G).range([0, innerWidth])}
			{@const y = scaleLinear().domain([0.8, 1]).range([innerHeight, 0])}
			<AxisY scale={y} {innerWidth} label={L.metric} ticks={4} format={(v) => acc(v, 2)} />
			<AxisX
				scale={x}
				{innerHeight}
				label={L.xAxis}
				tickValues={[-1, -0.5, 0, 0.5, 1]}
				format={(v) => num(sig3(10 ** v))}
			/>
			{#if showGrid}
				{#each CELLS as c, i (i)}
					<circle
						class="grid"
						cx={x(Math.log10(c.gamma))}
						cy={y(Math.max(0.8, cv(c).mean))}
						r="5"
					/>
				{/each}
			{/if}
			{#each tried as c, i (i)}
				<circle
					class={mode === 'model' ? 'draw' : 'mine'}
					cx={x(Math.log10(c.gamma))}
					cy={y(Math.max(0.8, cv(c).mean))}
					r="4.5"
				/>
				<line
					class={mode === 'model' ? 'rug draw-rug' : 'rug mine-rug'}
					x1={x(Math.log10(c.gamma))}
					x2={x(Math.log10(c.gamma))}
					y1={innerHeight}
					y2={innerHeight - 8}
				/>
			{/each}
		{/snippet}
	</Chart>
	<p class="note">
		{fill(L.distinct, {
			g: GAMMAS.length,
			who: mode === 'model' ? L.whoRandom : L.whoYou,
			r: distinctGammas
		})}
	</p>
</div>

{#if final}
	{@const rd = draws[bestDraw]}
	<div class="final">
		<h3>{L.finalTitle}</h3>
		<p class="note">{L.finalIntro}</p>
		<table class="tabular">
			<thead>
				<tr>
					<th scope="col"></th>
					<th scope="col">{L.colC}</th>
					<th scope="col">{L.colG}</th>
					<th scope="col">{L.colCv}</th>
					<th scope="col">{L.colTest}</th>
				</tr>
			</thead>
			<tbody>
				{#if mode === 'manual' && bestPick !== null}
					{@const c = picks[bestPick]}
					<tr>
						<th scope="row">{L.rowYours}</th>
						<td>{num(c.C)}</td>
						<td>{num(c.gamma)}</td>
						<td>{acc(cv(c).mean)}</td>
						<td>{acc(refit(c).test)}</td>
					</tr>
				{/if}
				<tr>
					<th scope="row">{fill(L.rowRandom, { i: bestDraw + 1, s: seed })}</th>
					<td>{num(rd.C)}</td>
					<td>{num(rd.gamma)}</td>
					<td>{acc(cv(rd).mean)}</td>
					<td>{acc(refit(rd).test)}</td>
				</tr>
				<tr>
					<th scope="row">{L.rowGrid}</th>
					<td>{num(gridBest.C)}</td>
					<td>{num(gridBest.gamma)}</td>
					<td>{acc(cv(gridBest).mean)}</td>
					<td>{acc(refit(gridBest).test)}</td>
				</tr>
			</tbody>
		</table>
		{#if landReady}
			{@const q = share(GOOD)}
			{@const qb = share(cv(gridBest).mean)}
			<p class="note strong">
				{fill(L.chance, {
					q: pct(q),
					qd: fmt(lang, q, 2),
					good: acc(GOOD),
					p: pct(hitProbability(q, N_DRAWS))
				})}
			</p>
			<p class="note">
				{fill(L.chanceBest, {
					best: acc(cv(gridBest).mean),
					q: pct(qb),
					p: pct(hitProbability(qb, N_DRAWS))
				})}
			</p>
		{:else}
			<p class="note">{L.computing}</p>
		{/if}
	</div>
{/if}

<style>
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
	.grid {
		fill: var(--surface);
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.grid.gbest {
		stroke: var(--ink);
		stroke-width: 3;
	}
	.draw {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.mine {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.draw.win,
	.mine.win {
		stroke: var(--ink);
		stroke-width: 2.5;
	}
	.draw.cur,
	.mine.cur {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.cross line {
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.rug {
		stroke-width: 1.5;
	}
	.draw-rug {
		stroke: var(--series-2);
	}
	.mine-rug {
		stroke: var(--series-3);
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
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
		min-width: 0;
	}
	.picks {
		display: grid;
		gap: 0.3rem;
	}
	.pick {
		font: inherit;
		font-size: 0.85rem;
		text-align: left;
		padding: 0.25rem 0.5rem;
		border-radius: 6px;
		border: 1px solid var(--border);
		background: var(--surface);
		color: var(--ink);
		cursor: pointer;
	}
	.pick.on {
		border-color: var(--ink);
		font-weight: 700;
	}
	.pick:focus-visible {
		outline: 2px solid var(--ink);
		outline-offset: 2px;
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
	.proj,
	.final {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.proj h3,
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
