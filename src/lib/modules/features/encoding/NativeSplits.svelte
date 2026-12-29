<!--
	Native categorical splits in HistGradientBoostingRegressor, on cityFlats (12 districts).
	Part 1, the first question about the district: You choose which districts go left, scored by
	the share of the squared error the question removes. Algorithm: scikit-learn's scan, which
	sorts the districts by G / (H + 10) and tries the cuts of the sorted list from both ends.
	Part 2: 100 boosted trees on size + district with ordinal codes, one-hot and native splits,
	test R² per tree, for 2, 4 or 31 leaves per tree.
-->
<script lang="ts">
	import { scaleBand, scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { CITY_DISTRICTS, cityFlats } from '#lib/data/features.ts';
	import { fitHgb, hgbStaged, scanCategories, splitCounts } from '#lib/ml/hgb.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonNative } from './python.ts';

	const MIN_LEAF = 20;
	const LEAVES = [2, 4, 31];

	const text = {
		en: {
			scenario:
				'{n} training flats in twelve districts, from Abbey to Station. Expensive and cheap districts alternate along the alphabet.',
			part1: 'The first question about the district',
			help: 'Click a district (or its button) to send it left or right. The score is the share of the squared error that this one question removes.',
			left: 'left',
			right: 'right',
			toggle: '{d}: goes {s}. Click to switch.',
			chart:
				'Bar chart of the mean rent of each district minus the mean of all flats, with one dot per flat. Filled bars go to the left side of the question, hollow bars to the right.',
			yAxis: 'rent − mean rent (€)',
			metric: 'Squared error removed (higher is better)',
			yours: 'Your question',
			bestNative: 'Native split',
			current: 'This cut',
			bestSoFar: 'Best cut so far',
			sides: 'Left: {l} flats, right: {r} flats.',
			tooFew:
				'scikit-learn would not ask this question: one side has fewer than min_samples_leaf = {m} flats.',
			sortStep:
				'Sorted by mean residual (strictly G / (H + 10), so small districts are pulled towards 0). No cut yet.',
			cutStep: 'Cut {i} of {k}, {dir}: {l} | the rest, removes {s}.',
			fromLeft: 'from the expensive end',
			fromRight: 'from the cheap end',
			cutNotAllowed: 'Cut {i} of {k}, {dir}: {l} | the rest, not allowed (fewer than {m} flats).',
			bestStep: 'Best of the {k} cuts: {l} | the rest, removes {s}.',
			compare: 'The best first question with each encoding',
			enc: 'encoding',
			question: 'what a question can do',
			removed: 'removed',
			ordinal: 'Ordinal codes',
			ordinalQ: 'code ≤ c (alphabetical)',
			oneHot: 'One-hot',
			oneHotQ: 'one district against the rest',
			native: 'Native',
			nativeQ: 'any group against the rest',
			yoursRow: 'Your question',
			brute:
				'Trying all 2047 ways to split twelve districts into two groups gives the same best question: {s}.',
			part2: 'The whole model: 100 trees on size and district',
			leaves: 'max_leaf_nodes (leaves per tree)',
			chart2:
				'Line chart of the test R² against the number of trees, for ordinal codes, one-hot and native categorical splits.',
			xAxis: 'number of trees',
			after: 'test R², {n} trees',
			splits: 'questions on the district',
			pythonLabel: 'Python code: native categorical splits'
		},
		de: {
			scenario:
				'{n} Trainingswohnungen in zwölf Stadtteilen, von Abtei bis Südbahnhof. Teure und günstige Stadtteile wechseln sich im Alphabet ab.',
			part1: 'Die erste Frage nach dem Stadtteil',
			help: 'Klick auf einen Stadtteil (oder seinen Knopf), um ihn nach links oder rechts zu schicken. Bewertet wird der Anteil des quadratischen Fehlers, den diese eine Frage beseitigt.',
			left: 'links',
			right: 'rechts',
			toggle: '{d}: geht nach {s}. Klicken zum Wechseln.',
			chart:
				'Balkendiagramm der mittleren Miete jedes Stadtteils minus dem Mittel aller Wohnungen, mit einem Punkt pro Wohnung. Gefüllte Balken gehen auf die linke Seite der Frage, hohle auf die rechte.',
			yAxis: 'Miete − mittlere Miete (€)',
			metric: 'Beseitigter quadratischer Fehler (höher ist besser)',
			yours: 'Deine Frage',
			bestNative: 'Native Aufteilung',
			current: 'Dieser Schnitt',
			bestSoFar: 'Bester Schnitt bisher',
			sides: 'Links: {l} Wohnungen, rechts: {r} Wohnungen.',
			tooFew:
				'scikit-learn würde diese Frage nicht stellen: Eine Seite hat weniger als min_samples_leaf = {m} Wohnungen.',
			sortStep:
				'Sortiert nach dem mittleren Residuum (genau: G / (H + 10), kleine Stadtteile rücken also Richtung 0). Noch kein Schnitt.',
			cutStep: 'Schnitt {i} von {k}, {dir}: {l} | der Rest, beseitigt {s}.',
			fromLeft: 'vom teuren Ende',
			fromRight: 'vom günstigen Ende',
			cutNotAllowed:
				'Schnitt {i} von {k}, {dir}: {l} | der Rest, nicht erlaubt (weniger als {m} Wohnungen).',
			bestStep: 'Der beste der {k} Schnitte: {l} | der Rest, beseitigt {s}.',
			compare: 'Die beste erste Frage mit jeder Kodierung',
			enc: 'Kodierung',
			question: 'was eine Frage kann',
			removed: 'beseitigt',
			ordinal: 'Ordinale Codes',
			ordinalQ: 'Code ≤ c (alphabetisch)',
			oneHot: 'One-Hot',
			oneHotQ: 'ein Stadtteil gegen den Rest',
			native: 'Nativ',
			nativeQ: 'jede Gruppe gegen den Rest',
			yoursRow: 'Deine Frage',
			brute:
				'Alle 2047 Arten, zwölf Stadtteile in zwei Gruppen zu teilen, durchprobiert, ergeben dieselbe beste Frage: {s}.',
			part2: 'Das ganze Modell: 100 Bäume auf Fläche und Stadtteil',
			leaves: 'max_leaf_nodes (Blätter pro Baum)',
			chart2:
				'Liniendiagramm des Test-R² über der Zahl der Bäume, für ordinale Codes, One-hot und native kategoriale Aufteilungen.',
			xAxis: 'Zahl der Bäume',
			after: 'Test-R², {n} Bäume',
			splits: 'Fragen nach dem Stadtteil',
			pythonLabel: 'Python-Code: native kategoriale Aufteilungen'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	/** German names in the same alphabetical order, so the ordinal codes stay alphabetical. */
	const NAMES_DE = [
		'Abtei',
		'Brücke',
		'Burgberg',
		'Docks',
		'Eichenpark',
		'Feldblick',
		'Gartenstadt',
		'Hafen',
		'Hanglage',
		'Markt',
		'Ortskern',
		'Südbahnhof'
	];
	const districtNames = $derived(lang === 'de' ? NAMES_DE : [...CITY_DISTRICTS]);
	const pct = (v: number) => fmt(lang, 100 * v, 1) + '\u00a0%';

	// --- Data and the first question ------------------------------------------------------
	const { train, test } = cityFlats();
	const K = CITY_DISTRICTS.length;
	const n = train.length;
	const meanRent = train.reduce((a, r) => a + r.rent, 0) / n;
	const resid = train.map((r) => r.rent - meanRent);
	const sst = resid.reduce((a, v) => a + v * v, 0);
	const sumR = Array(K).fill(0);
	const count = Array(K).fill(0);
	train.forEach((r, i) => {
		sumR[r.district] += resid[i];
		count[r.district]++;
	});
	const meanR = sumR.map((s, k) => s / count[k]);

	/** Share of the squared error removed by sending `left` (district indices) to the left. */
	function removed(left: number[]) {
		const set = new Set(left);
		let gl = 0;
		let nl = 0;
		for (let k = 0; k < K; k++)
			if (set.has(k)) {
				gl += sumR[k];
				nl += count[k];
			}
		const nr = n - nl;
		if (nl === 0 || nr === 0) return { share: 0, nl, nr };
		const gr = -gl; // the residuals sum to 0
		return { share: (gl * gl) / nl / sst + (gr * gr) / nr / sst, nl, nr };
	}

	// scikit-learn's scan works on gradients raw − y = −residual, at the root with value 0
	const scan = scanCategories(
		sumR.map((s) => -s),
		count,
		{ minSamplesLeaf: MIN_LEAF, value: 0 }
	);
	const sortedOrder = scan.sorted.map((c) => c.bin);
	const bestCut = scan.cuts[scan.best];
	const nativeBest = removed(bestCut.left).share;
	const ordinalBest = Math.max(
		...Array.from({ length: K - 1 }, (_, c) => removed(Array.from({ length: c + 1 }, (_, k) => k)))
			.filter((r) => r.nl >= MIN_LEAF && r.nr >= MIN_LEAF)
			.map((r) => r.share)
	);
	const oneHotBest = Math.max(
		...Array.from({ length: K }, (_, k) => removed([k]))
			.filter((r) => r.nl >= MIN_LEAF && r.nr >= MIN_LEAF)
			.map((r) => r.share)
	);

	let mode = $state<'manual' | 'model'>('manual');
	/** Districts you send left. Starts with the first half of the alphabet. */
	let yourLeft = $state<number[]>([0, 1, 2, 3, 4, 5]);
	const yours = $derived(removed(yourLeft));

	const nStates = scan.cuts.length + 2;
	const stepper = new Stepper({ interval: 900 });
	stepper.load(nStates, { play: false });
	$effect(() => () => stepper.pause());
	/** -1: sorted, no cut; then the cuts; the last state is the best cut. */
	const cutIndex = $derived(
		stepper.index === 0 ? -1 : stepper.index === nStates - 1 ? scan.best : stepper.index - 1
	);
	const algoLeft = $derived(cutIndex < 0 ? [] : scan.cuts[cutIndex].left);
	const bestSoFar = $derived.by(() => {
		let b = -1;
		const last = stepper.index === nStates - 1 ? scan.cuts.length - 1 : stepper.index - 1;
		for (let i = 0; i <= last; i++) {
			const g = scan.cuts[i].gain;
			if (g !== null && (b < 0 || g > scan.cuts[b].gain!)) b = i;
		}
		return b;
	});

	const manual = $derived(mode === 'manual');
	const shownLeft = $derived(manual ? yourLeft : algoLeft);
	const order = $derived(manual ? CITY_DISTRICTS.map((_, k) => k) : sortedOrder);
	const position = $derived(
		Object.fromEntries(order.map((d, i) => [d, i])) as Record<number, number>
	);
	const isLeft = (k: number) => shownLeft.includes(k);

	function toggle(k: number) {
		if (!manual) return;
		yourLeft = isLeft(k) ? yourLeft.filter((d) => d !== k) : [...yourLeft, k].sort((a, b) => a - b);
	}
	function reset() {
		yourLeft = [0, 1, 2, 3, 4, 5];
		stepper.load(nStates, { play: false });
	}

	const names = (ks: number[]) =>
		[...ks]
			.sort((a, b) => position[a] - position[b])
			.map((k) => districtNames[k])
			.join(', ');
	const stepText = $derived.by(() => {
		if (cutIndex < 0) return L.sortStep;
		const cut = scan.cuts[cutIndex];
		const vars = {
			i: cutIndex + 1,
			k: scan.cuts.length,
			dir: cut.direction === 1 ? L.fromLeft : L.fromRight,
			l: names(cut.left),
			s: pct(removed(cut.left).share),
			m: MIN_LEAF
		};
		if (stepper.index === nStates - 1) return fill(L.bestStep, vars);
		return fill(cut.gain === null ? L.cutNotAllowed : L.cutStep, vars);
	});
	/** Where the cut line sits: between positions p − 1 and p. */
	const cutAt = $derived.by(() => {
		if (manual || cutIndex < 0) return null;
		const cut = scan.cuts[cutIndex];
		return cut.direction === 1 ? cut.left.length : K - cut.left.length;
	});

	const yLo = Math.min(...resid) - 20;
	const yHi = Math.max(...resid) + 20;
	/** A fixed horizontal offset per flat, so the dots of a district do not sit on one line. */
	const jitter = train.map((_, i) => (((i * 0.618034) % 1) - 0.5) * 0.7);

	// --- Part 2: boosting with each encoding ----------------------------------------------
	const yTrain = train.map((r) => r.rent);
	const yTest = test.map((r) => r.rent);
	const testMean = yTest.reduce((a, b) => a + b, 0) / yTest.length;
	const testSst = yTest.reduce((a, v) => a + (v - testMean) ** 2, 0);
	const r2 = (p: number[]) => 1 - p.reduce((a, v, i) => a + (yTest[i] - v) ** 2, 0) / testSst;
	type Row = (typeof train)[number];
	const ENCODINGS = [
		{
			key: 'ordinal',
			color: 'var(--series-1)',
			enc: (r: Row) => [r.size, r.district],
			cat: [false, false]
		},
		{
			key: 'oneHot',
			color: 'var(--series-5)',
			enc: (r: Row) => [r.size, ...Array.from({ length: K }, (_, k) => +(r.district === k))],
			cat: Array(K + 1).fill(false)
		},
		{
			key: 'native',
			color: 'var(--series-2)',
			enc: (r: Row) => [r.size, r.district],
			cat: [false, true]
		}
	] as const;
	const cache: Record<number, { key: string; curve: number[]; districtSplits: number }[]> = {};
	function curves(leaves: number) {
		return (cache[leaves] ??= ENCODINGS.map((e) => {
			const m = fitHgb(train.map(e.enc), yTrain, {
				maxLeafNodes: leaves,
				categorical: [...e.cat]
			});
			const counts = splitCounts(m, e.cat.length);
			return {
				key: e.key,
				curve: hgbStaged(m, test.map(e.enc)).map(r2),
				districtSplits: counts.slice(1).reduce((a, b) => a + b, 0)
			};
		}));
	}
	let leaves = $state(31);
	const shown = $derived(curves(leaves));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const leafOptions = LEAVES.map((v) => ({ value: v, label: String(v) }));
	const encName = (key: string) => L[key as 'ordinal' | 'oneHot' | 'native'];
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<p class="scenario">{fill(L.scenario, { n })}</p>
	</div>

	<p class="subhead">{L.part1}</p>
	{#if manual}
		<p class="note">{L.help}</p>
		<div class="toggles">
			{#each districtNames as d, k (k)}
				<button
					type="button"
					class="tog"
					class:on={isLeft(k)}
					aria-pressed={isLeft(k)}
					aria-label={fill(L.toggle, { d, s: isLeft(k) ? L.left : L.right })}
					onclick={() => toggle(k)}
				>
					{d} <span class="side">{isLeft(k) ? '←' : '→'}</span>
				</button>
			{/each}
		</div>
	{:else}
		<PlayControls {stepper} />
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div>
			<Chart label={L.chart} height={260} margin={{ top: 10, right: 8, bottom: 70, left: 62 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleBand<number>()
						.domain(Array.from({ length: K }, (_, i) => i))
						.range([0, innerWidth])
						.padding(0.25)}
					{@const y = scaleLinear().domain([yLo, yHi]).nice().range([innerHeight, 0])}
					{@const step = x.step()}
					<AxisY
						scale={y}
						{innerWidth}
						ticks={5}
						grid
						label={L.yAxis}
						labelOffset={50}
						format={(v) => fmt(lang, v, 0)}
					/>
					<line class="zero" x1="0" x2={innerWidth} y1={y(0)} y2={y(0)} />
					{#each districtNames as d, k (k)}
						{@const left = isLeft(k)}
						<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
						<g
							class="band"
							class:clickable={manual}
							style="transform: translateX({x(position[k]) ?? 0}px)"
							onclick={() => toggle(k)}
						>
							<rect class="hit" x={-step * 0.12} width={step} y="0" height={innerHeight} />
							<rect
								class="bar"
								class:left
								x="0"
								width={x.bandwidth()}
								y={Math.min(y(0), y(meanR[k]))}
								height={Math.abs(y(meanR[k]) - y(0))}
							/>
							{#each train as r, i (i)}
								{#if r.district === k}
									<circle
										class="dot"
										cx={x.bandwidth() / 2 + jitter[i] * x.bandwidth()}
										cy={y(resid[i])}
										r="2"
									/>
								{/if}
							{/each}
							<text
								class="tick"
								transform="translate({x.bandwidth() / 2},{innerHeight + 10}) rotate(-40)">{d}</text
							>
						</g>
					{/each}
					{#if cutAt !== null}
						{@const cx = (x(cutAt) ?? innerWidth) - (step * x.paddingInner()) / 2}
						<line class="cut" x1={cx} x2={cx} y1="0" y2={innerHeight} />
					{/if}
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: L.left, color: 'var(--series-1)', kind: 'swatch', opacity: 0.55 },
					{ label: L.right, color: 'var(--ink-2)', kind: 'swatch', opacity: 0.15 }
				]}
			/>
		</div>

		<div class="readout">
			{#if manual}
				<Scoreboard
					metric={L.metric}
					yours={yours.share}
					yoursLabel={L.yours}
					best={nativeBest}
					bestLabel={L.bestNative}
					higherIsBetter
					tolerance={0.0005}
					format={pct}
				/>
				<p class="note tabular">{fill(L.sides, { l: yours.nl, r: yours.nr })}</p>
				{#if yours.nl < MIN_LEAF || yours.nr < MIN_LEAF}
					<p class="note warn">{fill(L.tooFew, { m: MIN_LEAF })}</p>
				{/if}
			{:else}
				<Scoreboard
					metric={L.metric}
					yours={cutIndex < 0 ? 0 : removed(algoLeft).share}
					yoursLabel={L.current}
					yoursColor="var(--series-2)"
					best={bestSoFar < 0 ? null : removed(scan.cuts[bestSoFar].left).share}
					bestLabel={L.bestSoFar}
					higherIsBetter
					matchedText=""
					showGap={false}
					format={pct}
				/>
				<p class="note tabular" aria-live="polite">{stepText}</p>
			{/if}

			<p class="subhead small">{L.compare}</p>
			<table class="tabular">
				<thead>
					<tr><th>{L.enc}</th><th>{L.question}</th><th class="num">{L.removed}</th></tr>
				</thead>
				<tbody>
					<tr><td>{L.ordinal}</td><td>{L.ordinalQ}</td><td class="num">{pct(ordinalBest)}</td></tr>
					<tr><td>{L.oneHot}</td><td>{L.oneHotQ}</td><td class="num">{pct(oneHotBest)}</td></tr>
					<tr class="strong"
						><td>{L.native}</td><td>{L.nativeQ}</td><td class="num">{pct(nativeBest)}</td></tr
					>
					{#if manual}
						<tr><td>{L.yoursRow}</td><td></td><td class="num">{pct(yours.share)}</td></tr>
					{/if}
				</tbody>
			</table>
			<p class="note">{fill(L.brute, { s: pct(nativeBest) })}</p>
		</div>
	</div>

	<p class="subhead">{L.part2}</p>
	<div class="field">
		<span class="label">{L.leaves}</span>
		<SegmentedControl label={L.leaves} options={leafOptions} bind:value={leaves} />
	</div>
	<div class="main">
		<div>
			<Chart label={L.chart2} height={240} margin={{ top: 10, right: 12, bottom: 42, left: 48 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const sx = scaleLinear().domain([0, 100]).range([0, innerWidth])}
					{@const sy = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} ticks={5} grid format={(v) => fmt(lang, v, 1)} />
					<AxisX scale={sx} {innerHeight} label={L.xAxis} ticks={5} />
					{#each shown as s, i (s.key)}
						<Line
							points={s.curve.map((v, t) => ({ x: t, y: Math.max(0, v) }))}
							xScale={sx}
							yScale={sy}
							color={ENCODINGS[i].color}
						/>
					{/each}
				{/snippet}
			</Chart>
			<Legend items={ENCODINGS.map((e) => ({ label: encName(e.key), color: e.color }))} />
		</div>
		<div class="readout">
			<table class="tabular">
				<thead>
					<tr>
						<th>{L.enc}</th>
						<th class="num">{fill(L.after, { n: 10 })}</th>
						<th class="num">{fill(L.after, { n: 100 })}</th>
						<th class="num">{L.splits}</th>
					</tr>
				</thead>
				<tbody>
					{#each shown as s (s.key)}
						<tr class:strong={s.key === 'native'}>
							<td>{encName(s.key)}</td>
							<td class="num">{fmt(lang, s.curve[10], 3)}</td>
							<td class="num">{fmt(lang, s.curve[100], 3)}</td>
							<td class="num">{s.districtSplits}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	</div>
</div>

<PythonPanel
	code={pythonNative({
		districts: districtNames,
		train,
		test,
		left: (manual ? yourLeft : bestCut.left).map((k) => districtNames[k]),
		maxLeafNodes: leaves
	})}
	label={L.pythonLabel}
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
	.scenario {
		margin: 0;
		flex: 1 1 18rem;
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.subhead {
		margin: 0;
		font-weight: 700;
		font-size: 0.95rem;
	}
	.subhead.small {
		font-size: 0.9rem;
		margin-top: 0.4rem;
	}
	.toggles {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem;
	}
	.tog {
		font: inherit;
		font-size: 0.8rem;
		padding: 0.15rem 0.45rem;
		border-radius: 5px;
		border: 1px solid var(--ink-2);
		background: var(--surface);
		color: var(--ink);
		cursor: pointer;
	}
	.tog.on {
		border-color: var(--series-1);
		box-shadow: inset 0 0 0 1px var(--series-1);
		background: var(--surface-2);
	}
	.side {
		color: var(--ink-2);
	}
	.buttons {
		display: flex;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(240px, 1fr);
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
	.band {
		transition: transform 0.6s ease;
	}
	@media (prefers-reduced-motion: reduce) {
		.band {
			transition: none;
		}
	}
	.band.clickable {
		cursor: pointer;
	}
	.hit {
		fill: transparent;
	}
	.bar {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.bar.left {
		fill: var(--series-1);
		fill-opacity: 0.55;
		stroke: var(--series-1);
	}
	.dot {
		fill: var(--ink);
		opacity: 0.45;
	}
	.zero {
		stroke: var(--axis);
	}
	.cut {
		stroke: var(--series-2);
		stroke-width: 2;
		stroke-dasharray: 4 3;
	}
	.tick {
		font-size: 0.72rem;
		fill: var(--ink-2);
		text-anchor: end;
	}
	table {
		border-collapse: collapse;
		font-size: 0.82rem;
		width: 100%;
	}
	th,
	td {
		text-align: left;
		padding: 0.15rem 0.35rem;
		border-bottom: 1px solid var(--border);
	}
	th {
		font-weight: 600;
		color: var(--ink-2);
	}
	.num {
		text-align: right;
	}
	tr.strong td {
		font-weight: 700;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.note.warn {
		color: var(--ink);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
