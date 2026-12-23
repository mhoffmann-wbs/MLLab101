<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { knnLeaveOneOut, knnPredict, knnProba, knnVotes, neighbors } from '#lib/ml/knn.ts';
	import { pointsToXY } from '#lib/ml/metrics.ts';
	import { standardize } from '#lib/ml/linear.ts';
	import {
		BEAK_DOMAIN,
		BIRD_CLASSES,
		WEIGHT_DOMAIN,
		WEIGHT_WING_DOMAIN,
		WING_DOMAIN,
		birds,
		newBirds,
		newWeighedBirds,
		weighedBirds
	} from '#lib/data/birds.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DecisionRegion from '#lib/viz/DecisionRegion.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const START_K = 5;
	const K_MAX = 25;
	const N_CLASSES = 3;

	const text = {
		en: {
			k: 'k (neighbours that vote)',
			wing: 'Wing length (cm)',
			beak: 'Beak length (mm)',
			chart:
				'Scatter plot of wing length against beak length for three bird species, with a new bird to classify and its nearest neighbours.',
			chartRegion:
				'Scatter plot of wing length against beak length for three bird species with the decision regions of the nearest-neighbour vote.',
			round: 'New bird {i} of {n}',
			ask: 'Which species is the new bird? Look at its surroundings, count, then pick.',
			say: 'I say:',
			hint: 'Now drag the new bird around: the neighbours and the vote follow.',
			drag: 'New bird at wing {x} cm, beak {y} mm',
			unknown: 'New bird, species unknown',
			votes: 'Votes of the {k} nearest',
			vote: '{n} {name}',
			voteIs: 'The vote says: {name}.',
			tie: ' A tie goes to the species listed first.',
			you: 'You said {name}, the algorithm says {alg}, the bird is a {truth}.',
			next: 'Next bird',
			again: 'Play again',
			done: 'That was the last bird. Change k and play again to see how the vote changes.',
			legClass: '{name}',
			legNew: 'new bird',
			legNeighbours: 'k nearest',
			scoreMetric: 'Accuracy on the birds so far',
			sweep: 'Sweep k from 1 to 25',
			sweepAgain: 'Sweep again',
			looTitle: 'Leave-one-out accuracy',
			looChart:
				'Line chart of the leave-one-out accuracy for k from 1 to 25, with the current k marked.',
			kAxis: 'k',
			accAxis: 'accuracy',
			looNow: 'At k = {k}, {pct} of the birds are classified correctly from all the others.',
			bestK: 'Best in this range: k = {k} ({pct}).',
			regionNote:
				'Small k: the boundary follows every single bird. Large k: it smooths out and small groups vanish.',
			exBeak: 'Wing & beak',
			exWeight: 'Wing & weight',
			scenarioBeak:
				'54 birds of three species: wing length (cm) and beak length (mm), similar ranges.',
			scenarioWeight:
				'The same species, now with wing length (cm) and body weight (g). Weight spans about 150 g, wing length only about 9 cm.',
			weight: 'Weight (g)',
			chartW:
				'Scatter plot of wing length against body weight for three bird species, with a new bird to classify and its nearest neighbours.',
			chartRegionW:
				'Scatter plot of wing length against body weight for three bird species with the decision regions of the nearest-neighbour vote.',
			dragW: 'New bird at wing {x} cm, weight {y} g',
			features: 'Features',
			raw: 'raw (cm, g)',
			scaled: 'standardised',
			rawNote:
				'Raw units: 1 g counts as much as 1 cm, so the neighbourhood is a flat band. The neighbours have about the right weight, whatever their wing length.',
			scaledNote:
				'Standardised: each feature is divided by its standard deviation, so 1 cm of wing counts as much as about {g} g of weight.',
			compare: 'Raw: {raw}, standardised: {scaled} (dashed: the other one).',
			beat: 'You beat the algorithm!'
		},
		de: {
			k: 'k (abstimmende Nachbarn)',
			wing: 'Flügellänge (cm)',
			beak: 'Schnabellänge (mm)',
			chart:
				'Streudiagramm von Flügel- gegen Schnabellänge für drei Vogelarten, mit einem neuen Vogel und seinen nächsten Nachbarn.',
			chartRegion:
				'Streudiagramm von Flügel- gegen Schnabellänge für drei Vogelarten mit den Entscheidungsgebieten der Nachbarschaftsabstimmung.',
			round: 'Neuer Vogel {i} von {n}',
			ask: 'Welche Art ist der neue Vogel? Sieh dir seine Umgebung an, zähl ab und wähle.',
			say: 'Ich sage:',
			hint: 'Zieh den neuen Vogel nun umher: Nachbarn und Abstimmung folgen.',
			drag: 'Neuer Vogel bei Flügel {x} cm, Schnabel {y} mm',
			unknown: 'Neuer Vogel, Art unbekannt',
			votes: 'Stimmen der {k} nächsten',
			vote: '{n} {name}',
			voteIs: 'Die Abstimmung ergibt: {name}.',
			tie: ' Bei Gleichstand gewinnt die zuerst genannte Art.',
			you: 'Du hast {name} gesagt, der Algorithmus sagt {alg}, der Vogel ist tatsächlich: {truth}.',
			next: 'Nächster Vogel',
			again: 'Nochmal spielen',
			done: 'Das war der letzte Vogel. Ändere k und spiel nochmal, um zu sehen, wie sich die Abstimmung ändert.',
			legClass: '{name}',
			legNew: 'neuer Vogel',
			legNeighbours: 'k nächste',
			scoreMetric: 'Trefferquote bei den bisherigen Vögeln',
			sweep: 'k von 1 bis 25 durchlaufen',
			sweepAgain: 'Nochmal durchlaufen',
			looTitle: 'Leave-one-out-Trefferquote',
			looChart:
				'Liniendiagramm der Leave-one-out-Trefferquote für k von 1 bis 25, das aktuelle k ist markiert.',
			kAxis: 'k',
			accAxis: 'Trefferquote',
			looNow: 'Bei k = {k} werden {pct} der Vögel anhand aller anderen richtig eingeordnet.',
			bestK: 'Bestes k in diesem Bereich: k = {k} ({pct}).',
			regionNote:
				'Kleines k: Die Grenze folgt jedem einzelnen Vogel. Großes k: Sie glättet sich, und kleine Gruppen verschwinden.',
			exBeak: 'Flügel & Schnabel',
			exWeight: 'Flügel & Gewicht',
			scenarioBeak:
				'54 Vögel dreier Arten: Flügellänge (cm) und Schnabellänge (mm), ähnliche Wertebereiche.',
			scenarioWeight:
				'Dieselben Arten, jetzt mit Flügellänge (cm) und Körpergewicht (g). Das Gewicht streut über etwa 150 g, die Flügellänge nur über etwa 9 cm.',
			weight: 'Gewicht (g)',
			chartW:
				'Streudiagramm von Flügellänge gegen Körpergewicht für drei Vogelarten, mit einem neuen Vogel und seinen nächsten Nachbarn.',
			chartRegionW:
				'Streudiagramm von Flügellänge gegen Körpergewicht für drei Vogelarten mit den Entscheidungsgebieten der Nachbarschaftsabstimmung.',
			dragW: 'Neuer Vogel bei Flügel {x} cm, Gewicht {y} g',
			features: 'Merkmale',
			raw: 'roh (cm, g)',
			scaled: 'standardisiert',
			rawNote:
				'Rohe Einheiten: 1 g zählt so viel wie 1 cm, die Nachbarschaft ist also ein flaches Band. Die Nachbarn haben ungefähr das richtige Gewicht, egal welche Flügellänge.',
			scaledNote:
				'Standardisiert: Jedes Merkmal wird durch seine Standardabweichung geteilt, 1 cm Flügel zählt also so viel wie etwa {g} g Gewicht.',
			compare: 'Roh: {raw}, standardisiert: {scaled} (gestrichelt: die andere Variante).',
			beat: 'Du hast den Algorithmus geschlagen!'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const names = $derived(BIRD_CLASSES.map((c) => c[lang]));
	const pct = (v: number) => `${fmt(lang, v * 100, 0)} %`;

	type Example = 'beak' | 'weight';
	type Scaling = 'raw' | 'scaled';

	/** Leave-one-out accuracy for every k (a fresh StandardScaler per fold when scaled). */
	const looCurve = (Xr: number[][], yr: number[], scaled: boolean) =>
		Array.from({ length: K_MAX }, (_, i) => knnLeaveOneOut(Xr, yr, i + 1, N_CLASSES, { scaled }));
	function dataset(
		train: ReturnType<typeof birds>,
		tests: ReturnType<typeof birds>,
		both: boolean
	) {
		const { X, y } = pointsToXY(train);
		return {
			train,
			tests,
			X,
			y,
			stats: standardize(X),
			loo: { raw: looCurve(X, y, false), scaled: both ? looCurve(X, y, true) : [] }
		};
	}
	const sets = {
		beak: dataset(birds(), newBirds(), false),
		weight: dataset(weighedBirds(), newWeighedBirds(), true)
	};
	const N_TESTS = sets.beak.tests.length;

	let example = $state<Example>('beak');
	let scaling = $state<Scaling>('raw');
	const ds = $derived(sets[example]);
	const train = $derived(ds.train);
	const tests = $derived(ds.tests);
	const y = $derived(ds.y);
	const isScaled = $derived(example === 'weight' && scaling === 'scaled');
	/** The training rows in the space the distance is measured in. */
	const X = $derived(isScaled ? ds.stats.Z : ds.X);
	/** A point in data units → the distance space. */
	const toSpace = (p: [number, number]): number[] =>
		isScaled ? standardize([p], ds.stats).Z[0] : p;
	const unitX = $derived(isScaled ? ds.stats.sd[0] : 1);
	const unitY = $derived(isScaled ? ds.stats.sd[1] : 1);
	const loo = $derived(isScaled ? ds.loo.scaled : ds.loo.raw);
	const looOther = $derived(example === 'weight' ? (isScaled ? ds.loo.raw : ds.loo.scaled) : null);
	const bestIdx = $derived(loo.reduce((b, v, i) => (v > loo[b] + 1e-12 ? i : b), 0));
	const looMin = $derived(
		Math.min(0.5, Math.floor(Math.min(...loo, ...(looOther ?? [])) * 10) / 10)
	);

	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(START_K);
	let round = $state(0);
	let finished = $state(false);
	let guesses = $state<(number | null)[]>(Array(N_TESTS).fill(null));
	let qx = $state(sets.beak.tests[0].x1);
	let qy = $state(sets.beak.tests[0].x2);

	const stepper = new Stepper({ interval: 220 });
	let sweeping = $state(false);
	$effect(() => () => stepper.pause());
	$effect(() => {
		if (sweeping) k = stepper.index + 1;
	});

	const current = $derived(tests[round]);
	const guess = $derived(guesses[round]);
	const revealed = $derived(guess !== null);
	const query = $derived(toSpace([qx, qy]));
	const nbs = $derived(neighbors(X, query, k));
	const votes = $derived(knnVotes(X, y, query, k, N_CLASSES));
	const vote = $derived(knnPredict(X, y, query, k, N_CLASSES));
	const tied = $derived(votes.filter((v) => v === Math.max(...votes)).length > 1);
	const radius = $derived(nbs.length ? nbs[nbs.length - 1].distance : 0);
	const nbSet = $derived(new Set(nbs.map((n) => n.index)));

	const played = $derived(guesses.flatMap((g, i) => (g === null ? [] : [i])));
	const yourHits = $derived(played.filter((i) => guesses[i] === tests[i].label).length);
	const algHits = $derived(
		played.filter(
			(i) => knnPredict(X, y, toSpace([tests[i].x1, tests[i].x2]), k, N_CLASSES) === tests[i].label
		).length
	);
	const algAtStart = $derived(knnPredict(X, y, toSpace([current.x1, current.x2]), k, N_CLASSES));

	function place(i: number) {
		qx = tests[i].x1;
		qy = tests[i].x2;
	}
	function choose(c: number) {
		if (revealed) return;
		guesses[round] = c;
	}
	function next() {
		if (round < N_TESTS - 1) {
			round++;
			place(round);
		} else finished = true;
	}
	function restart() {
		guesses = Array(N_TESTS).fill(null);
		round = 0;
		finished = false;
		place(0);
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		sweeping = false;
		k = START_K;
		restart();
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		scaling = 'raw';
		stepper.pause();
		stepper.load(0, { play: false });
		sweeping = false;
		restart();
	}
	function setMode(m: 'manual' | 'model') {
		if (m !== 'model') {
			stepper.pause();
			sweeping = false;
		}
	}
	$effect(() => {
		setMode(mode);
	});
	function runSweep() {
		sweeping = true;
		stepper.load(K_MAX);
	}
	const setQuery = (pts: Point[]) => {
		qx = Number(pts[0].x.toFixed(example === 'weight' ? 1 : 2));
		qy = Number(pts[0].y.toFixed(example === 'weight' ? 0 : 2));
	};
	const xDomain = $derived(example === 'weight' ? WEIGHT_WING_DOMAIN : WING_DOMAIN);
	const yDomain = $derived(example === 'weight' ? WEIGHT_DOMAIN : BEAK_DOMAIN);
	const exampleOptions = $derived([
		{ value: 'beak' as const, label: L.exBeak },
		{ value: 'weight' as const, label: L.exWeight }
	]);
	const scalingOptions = $derived([
		{ value: 'raw' as const, label: L.raw },
		{ value: 'scaled' as const, label: L.scaled }
	]);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.8, 300), 460)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		...BIRD_CLASSES.map((c, i) => ({
			label: c[lang],
			color: `var(--series-${i + 1})`,
			kind: 'dot' as const
		}))
	]);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const proba = (a: number, b: number) => knnProba(X, y, toSpace([a, b]), k, N_CLASSES);
</script>

{#snippet mark(c: number, cx: number, cy: number, ring: boolean)}
	{@const r = 5}
	{#if c === 0}
		<circle class="pt" class:ring {cx} {cy} r={r + 0.5} fill="var(--series-1)" />
	{:else if c === 1}
		<rect
			class="pt"
			class:ring
			x={cx - r}
			y={cy - r}
			width={2 * r}
			height={2 * r}
			fill="var(--series-2)"
		/>
	{:else}
		<path
			class="pt"
			class:ring
			d="M{cx},{cy - r - 1.5}L{cx + r + 1.5},{cy + r}L{cx - r - 1.5},{cy + r}Z"
			fill="var(--series-3)"
		/>
	{/if}
{/snippet}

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
		<p class="note scenario">
			{example === 'weight' ? L.scenarioWeight : L.scenarioBeak}
		</p>
	</div>
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if example === 'weight'}
			<div class="field">
				<span class="label">{L.features}</span>
				<SegmentedControl label={L.features} options={scalingOptions} bind:value={scaling} />
			</div>
		{/if}
	</div>

	<div class="controls">
		<Slider label={L.k} bind:value={k} min={1} max={K_MAX} step={1} format={(v) => String(v)} />
		{#if mode === 'model'}
			<div class="buttons">
				<Button variant="primary" onclick={runSweep}>{sweeping ? L.sweepAgain : L.sweep}</Button>
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		{:else}
			<div class="buttons">
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		{/if}
	</div>
	{#if mode === 'model'}<PlayControls {stepper} />{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={example === 'weight'
					? mode === 'model'
						? L.chartRegionW
						: L.chartW
					: mode === 'model'
						? L.chartRegion
						: L.chart}
				height={chartHeight}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(xDomain).range([0, innerWidth])}
					{@const yS = scaleLinear().domain(yDomain).range([innerHeight, 0])}
					{#if mode === 'model'}
						<DecisionRegion
							probabilities={proba}
							xScale={x}
							yScale={yS}
							{innerWidth}
							{innerHeight}
							cells={40}
						/>
					{/if}
					<AxisY
						scale={yS}
						{innerWidth}
						label={example === 'weight' ? L.weight : L.beak}
						grid={mode === 'manual'}
						format={fmtNum}
					/>
					<AxisX scale={x} {innerHeight} label={L.wing} ticks={6} format={fmtNum} />

					{#if mode === 'manual' && revealed && !finished}
						<!-- A nested svg clips the neighbourhood to the plot (it is very wide on raw units). -->
						<svg width={innerWidth} height={innerHeight} class="clip">
							<ellipse
								class="reach"
								cx={x(qx)}
								cy={yS(qy)}
								rx={Math.abs(x(radius * unitX) - x(0))}
								ry={Math.abs(yS(radius * unitY) - yS(0))}
							/>
						</svg>
						{#each nbs as n (n.index)}
							<line
								class="link"
								x1={x(qx)}
								y1={yS(qy)}
								x2={x(train[n.index].x1)}
								y2={yS(train[n.index].x2)}
							/>
						{/each}
					{/if}

					{#each train as p, i (i)}
						{@render mark(
							p.label,
							x(p.x1),
							yS(p.x2),
							mode === 'manual' && revealed && !finished && nbSet.has(i)
						)}
					{/each}

					{#if mode === 'manual' && !finished}
						{#if revealed}
							<DraggablePoints
								bind:points={() => [{ x: qx, y: qy }], setQuery}
								xScale={x}
								yScale={yS}
								{innerWidth}
								{innerHeight}
								stepX={0.1}
								stepY={example === 'weight' ? 1 : 0.1}
								radius={8}
								color="var(--ink)"
								describe={(p) =>
									example === 'weight'
										? fill(L.dragW, { x: fmt(lang, p.x, 1), y: fmt(lang, p.y, 0) })
										: fill(L.drag, { x: fmt(lang, p.x, 1), y: fmt(lang, p.y, 1) })}
							/>
						{:else}
							<g role="img" aria-label={L.unknown}>
								<circle class="query" cx={x(qx)} cy={yS(qy)} r="9" />
								<text class="qmark" x={x(qx)} y={yS(qy)} dy="0.35em" text-anchor="middle">?</text>
							</g>
						{/if}
					{/if}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
			{#if example === 'weight'}
				<p class="hint">
					{isScaled
						? fill(L.scaledNote, { g: fmt(lang, ds.stats.sd[1] / ds.stats.sd[0], 0) })
						: L.rawNote}
				</p>
			{/if}
			{#if mode === 'manual'}
				<p class="hint">
					{#if finished}{L.done}{:else if revealed}{L.hint}{:else}{L.ask}{/if}
				</p>
			{:else}
				<p class="hint">{L.regionNote}</p>
			{/if}
		</div>

		<div class="readout">
			{#if mode === 'manual'}
				{#if !finished}
					<p class="round">{fill(L.round, { i: round + 1, n: N_TESTS })}</p>
					{#if !revealed}
						<div class="guess" role="group" aria-label={L.say}>
							<span class="label">{L.say}</span>
							{#each names as name, c (c)}
								<button type="button" class="choice" onclick={() => choose(c)}>
									<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true">
										{@render mark(c, 0, 0, false)}
									</svg>
									{name}
								</button>
							{/each}
						</div>
					{:else}
						<div class="votes" role="status">
							<p class="label">{fill(L.votes, { k })}</p>
							{#each names as name, c (c)}
								<div class="vrow">
									<span class="vname">
										<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true">
											{@render mark(c, 0, 0, false)}
										</svg>
										{name}
									</span>
									<strong class="tabular">{votes[c]}</strong>
									<div class="bar">
										<div
											class="fillbar"
											style:width="{(votes[c] / Math.max(1, k)) * 100}%"
											style:background="var(--series-{c + 1})"
										></div>
									</div>
								</div>
							{/each}
							<p class="verdict">
								{fill(L.voteIs, { name: names[vote] })}{tied ? L.tie : ''}
							</p>
							<p class="note">
								{fill(L.you, {
									name: names[guess ?? 0],
									alg: names[algAtStart],
									truth: names[current.label]
								})}
							</p>
						</div>
						<div class="buttons">
							<Button variant="primary" onclick={next}>{L.next}</Button>
						</div>
					{/if}
				{:else}
					<p class="note">{L.done}</p>
					<div class="buttons">
						<Button variant="primary" onclick={restart}>{L.again}</Button>
					</div>
				{/if}
				{#if played.length}
					<Scoreboard
						metric="{L.scoreMetric} ({played.length}/{N_TESTS})"
						yours={yourHits / played.length}
						best={algHits / played.length}
						bestLabel={t(lang, 'fit.model')}
						higherIsBetter
						tolerance={0}
						matchedText={yourHits > algHits ? L.beat : undefined}
						format={pct}
					/>
				{/if}
			{:else}
				<div class="stat">
					<p class="label">{L.looTitle}</p>
					<p class="eq tabular">k = {k}: {pct(loo[k - 1])}</p>
					<p class="note">{fill(L.looNow, { k, pct: pct(loo[k - 1]) })}</p>
					<p class="note">{fill(L.bestK, { k: bestIdx + 1, pct: pct(loo[bestIdx]) })}</p>
					{#if example === 'weight'}
						<p class="note">
							{fill(L.compare, {
								raw: pct(ds.loo.raw[k - 1]),
								scaled: pct(ds.loo.scaled[k - 1])
							})}
						</p>
					{/if}
				</div>
				<Chart label={L.looChart} height={170} margin={{ top: 8, right: 10, bottom: 34, left: 44 }}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([1, K_MAX]).range([0, innerWidth])}
						{@const sy = scaleLinear().domain([looMin, 1]).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => pct(v)} />
						<AxisX scale={sx} {innerHeight} ticks={5} label={L.kAxis} />
						{#if looOther}
							<Line
								points={looOther.map((v, i) => ({ x: i + 1, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--ink-2)"
								dashed
							/>
						{/if}
						<Line
							points={loo.map((v, i) => ({ x: i + 1, y: v }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-2)"
						/>
						<line class="kmark" x1={sx(k)} x2={sx(k)} y1="0" y2={innerHeight} />
						<circle class="kdot" cx={sx(k)} cy={sy(loo[k - 1])} r="5" />
					{/snippet}
				</Chart>
				<p class="note">{L.accAxis}</p>
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={python({
		example,
		scaled: isScaled,
		wing: train.map((p) => p.x1),
		second: train.map((p) => p.x2),
		species: train.map((p) => p.label),
		names: BIRD_CLASSES.map((c) => c.en),
		k,
		query: [qx, qy]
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
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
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
		margin: 0;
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
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	:global(.pt) {
		stroke: var(--surface);
		stroke-width: 1;
	}
	:global(.pt.ring) {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.query {
		fill: var(--surface);
		stroke: var(--ink);
		stroke-width: 2.5;
	}
	.qmark {
		fill: var(--ink);
		font: 700 12px var(--font);
	}
	.clip {
		overflow: hidden;
	}
	.reach {
		fill: color-mix(in srgb, var(--ink) 6%, transparent);
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 5 4;
	}
	.link {
		stroke: var(--ink-2);
		stroke-width: 1.2;
	}
	.kmark {
		stroke: var(--ink-2);
		stroke-dasharray: 4 3;
	}
	.kdot {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
	}
	.round {
		font-weight: 700;
		margin: 0;
	}
	.guess {
		display: grid;
		gap: 0.4rem;
		justify-items: stretch;
	}
	.choice {
		display: flex;
		align-items: center;
		gap: 0.5rem;
		border-radius: 8px;
		padding: 0.5rem 0.85rem;
		font-size: 0.95rem;
		font-weight: 600;
		cursor: pointer;
		border: 1px solid var(--border);
		background: var(--surface);
		color: var(--ink);
	}
	.choice:hover {
		border-color: var(--accent);
	}
	.votes {
		display: grid;
		gap: 0.35rem;
	}
	.vrow {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.1rem 0.75rem;
		font-size: 0.9rem;
	}
	.vname {
		display: inline-flex;
		align-items: center;
		gap: 0.4rem;
	}
	.bar {
		grid-column: 1 / -1;
		height: 8px;
		border-radius: 4px;
		background: var(--grid);
		overflow: hidden;
	}
	.fillbar {
		height: 100%;
	}
	.verdict {
		font-weight: 700;
		margin: 0.25rem 0 0;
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
