<!--
	Feature hashing of the street column: every street goes to column |murmurhash3(street=S…)| mod
	n_features, with a sign if alternate_sign is on. You: choose n_features and the sign; the
	buckets show which streets share a column. Algorithm: every n_features from 4 to 1024, with and
	without the sign, by test R² of Ridge(alpha=3) on rent ~ size + hashed street.
-->
<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { STREET_TRAIN_SIZE, streetFlats } from '#lib/data/features.ts';
	import { featureHash, hashBucket } from '#lib/ml/features.ts';
	import { fitRidge, r2Linear } from '#lib/ml/linear.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonHashing } from './python.ts';

	const SIZES = [4, 8, 16, 32, 64, 128, 256, 1024];
	const ALPHA = 3;
	/** Above this many columns only the shared ones are listed. */
	const LIST_ALL_UP_TO = 32;

	const text = {
		en: {
			n: 'n_features (columns)',
			sign: 'alternate_sign',
			on: 'on',
			off: 'off',
			metric: 'R² on the test flats (higher is better)',
			yours: 'Hashing',
			oneHot: 'One-hot, {k} columns',
			stats:
				'{used} of {n} columns are used by the {k} training streets; {shared} of them share a column with another street. {newInto} of the {newK} streets that only appear in the test set land on a column learned from other streets.',
			bucketsAll: 'Every column and the streets hashed into it',
			bucketsShared:
				'Columns shared by more than one street (the other used columns hold one street each)',
			legTrain: 'street in the training set',
			legNew: 'street only in the test set',
			legMinus: '− : this street adds −1 to its column',
			col: 'column {c}',
			chartTitle: 'Test R² for every number of columns',
			chart:
				'Line chart of the test R² of hashing against the number of columns, with and without alternate_sign, and horizontal lines for one-hot and for size alone.',
			xAxis: 'n_features (log scale)',
			legOn: 'hashing, alternate_sign on',
			legOff: 'hashing, alternate_sign off',
			legOneHot: 'one-hot',
			legSize: 'size alone',
			best: 'Best: n_features = {n}, alternate_sign {s}, test R² {r}.',
			trainLine: 'Training R² {tr}, test R² {te}.',
			pythonLabel: 'Python code: feature hashing'
		},
		de: {
			n: 'n_features (Spalten)',
			sign: 'alternate_sign',
			on: 'an',
			off: 'aus',
			metric: 'R² auf den Testwohnungen (höher ist besser)',
			yours: 'Hashing',
			oneHot: 'One-hot, {k} Spalten',
			stats:
				'{used} von {n} Spalten werden von den {k} Trainingsstraßen benutzt; {shared} davon teilen sich eine Spalte mit einer anderen Straße. {newInto} der {newK} Straßen, die nur im Testdatensatz vorkommen, landen auf einer Spalte, die von anderen Straßen gelernt wurde.',
			bucketsAll: 'Jede Spalte und die Straßen, die in sie gehasht werden',
			bucketsShared:
				'Spalten, die sich mehrere Straßen teilen (die anderen benutzten Spalten haben je eine Straße)',
			legTrain: 'Straße im Trainingsdatensatz',
			legNew: 'Straße nur im Testdatensatz',
			legMinus: '− : diese Straße trägt −1 in ihre Spalte ein',
			col: 'Spalte {c}',
			chartTitle: 'Test-R² für jede Spaltenzahl',
			chart:
				'Liniendiagramm des Test-R² von Hashing über der Spaltenzahl, mit und ohne alternate_sign, und waagrechte Linien für One-hot und für die Größe allein.',
			xAxis: 'n_features (logarithmisch)',
			legOn: 'Hashing, alternate_sign an',
			legOff: 'Hashing, alternate_sign aus',
			legOneHot: 'One-hot',
			legSize: 'Größe allein',
			best: 'Am besten: n_features = {n}, alternate_sign {s}, Test-R² {r}.',
			trainLine: 'Trainings-R² {tr}, Test-R² {te}.',
			pythonLabel: 'Python-Code: Feature Hashing'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const { rows } = streetFlats();
	const train = rows.slice(0, STREET_TRAIN_SIZE);
	const test = rows.slice(STREET_TRAIN_SIZE);
	const y = train.map((r) => r.rent);
	const yTest = test.map((r) => r.rent);
	const trainStreets = [...new Set(train.map((r) => r.street))].sort();
	const newStreets = [...new Set(test.map((r) => r.street))]
		.filter((s) => !trainStreets.includes(s))
		.sort();

	/** Train and test R² of Ridge(alpha=3) on rent ~ size + extra columns. */
	function score(extra: number[][], extraTest: number[][]) {
		const X = train.map((r, i) => [r.size, ...extra[i]]);
		const Xt = test.map((r, i) => [r.size, ...extraTest[i]]);
		const m = fitRidge(X, y, ALPHA);
		return { train: r2Linear(m, X, y), test: r2Linear(m, Xt, yTest) };
	}
	const hashed = (n: number, alt: boolean) =>
		score(
			featureHash(
				train.map((r) => ({ street: r.street })),
				n,
				alt
			),
			featureHash(
				test.map((r) => ({ street: r.street })),
				n,
				alt
			)
		);
	const sizeOnly = score(
		train.map(() => []),
		test.map(() => [])
	);
	const oneHot = (() => {
		const enc = (s: string) => trainStreets.map((c) => (c === s ? 1 : 0));
		return score(
			train.map((r) => enc(r.street)),
			test.map((r) => enc(r.street))
		);
	})();
	/** Every setting, computed once (static data). */
	const sweep = SIZES.map((n) => ({ n, on: hashed(n, true), off: hashed(n, false) }));
	const best = sweep
		.flatMap((s) => [
			{ n: s.n, sign: 'on' as const, r: s.on },
			{ n: s.n, sign: 'off' as const, r: s.off }
		])
		.reduce((a, b) => (b.r.test > a.r.test ? b : a));

	let mode = $state<'manual' | 'model'>('manual');
	let nFeatures = $state(16);
	let sign = $state<'on' | 'off'>('on');
	const shownN = $derived(mode === 'model' ? best.n : nFeatures);
	const shownSign = $derived(mode === 'model' ? best.sign : sign);
	const current = $derived.by(() => {
		const s = sweep.find((x) => x.n === shownN)!;
		return shownSign === 'on' ? s.on : s.off;
	});

	/** Streets per column, training streets first. */
	const buckets = $derived.by(() => {
		const map: Record<number, { street: string; sign: 1 | -1; isNew: boolean }[]> = {};
		for (const [list, isNew] of [
			[trainStreets, false],
			[newStreets, true]
		] as const)
			for (const s of list) {
				const { index, sign: sg } = hashBucket(`street=${s}`, shownN, shownSign === 'on');
				(map[index] ??= []).push({ street: s, sign: sg, isNew });
			}
		return Object.entries(map)
			.map(([c, v]) => [Number(c), v] as const)
			.sort((a, b) => a[0] - b[0]);
	});
	const stats = $derived.by(() => {
		const trained = buckets.filter(([, v]) => v.some((s) => !s.isNew));
		const shared = trained
			.map(([, v]) => v.filter((s) => !s.isNew).length)
			.filter((c) => c > 1)
			.reduce((a, c) => a + c, 0);
		const newInto = buckets
			.filter(([, v]) => v.some((s) => !s.isNew))
			.reduce((a, [, v]) => a + v.filter((s) => s.isNew).length, 0);
		return { used: trained.length, shared, newInto };
	});
	const listed = $derived(
		shownN <= LIST_ALL_UP_TO ? buckets : buckets.filter(([, v]) => v.length > 1)
	);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const sizeOptions = SIZES.map((n) => ({ value: n, label: String(n) }));
	const signOptions = $derived([
		{ value: 'on' as const, label: L.on },
		{ value: 'off' as const, label: L.off }
	]);
	const f3 = (v: number) => fmt(lang, v, 3);
	const lo = Math.min(sizeOnly.test, oneHot.test, ...sweep.flatMap((s) => [s.on.test, s.off.test]));
	const hi = Math.max(sizeOnly.test, oneHot.test, ...sweep.flatMap((s) => [s.on.test, s.off.test]));
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if mode === 'manual'}
			<div class="field">
				<span class="label">{L.n}</span>
				<SegmentedControl label={L.n} options={sizeOptions} bind:value={nFeatures} />
			</div>
			<div class="field">
				<span class="label">{L.sign}</span>
				<SegmentedControl label={L.sign} options={signOptions} bind:value={sign} />
			</div>
		{/if}
	</div>

	<div class="main">
		<div class="buckets">
			<p class="note">
				{fill(L.stats, {
					used: stats.used,
					n: shownN,
					k: trainStreets.length,
					shared: stats.shared,
					newInto: stats.newInto,
					newK: newStreets.length
				})}
			</p>
			<p class="subhead">{shownN <= LIST_ALL_UP_TO ? L.bucketsAll : L.bucketsShared}</p>
			<ul class="grid" class:dense={shownN <= 8}>
				{#each listed as [c, list] (c)}
					<li class:shared={list.filter((s) => !s.isNew).length > 1}>
						<span class="col">{fill(L.col, { c })}</span>
						<span class="chips">
							{#each list as s (s.street)}
								<span class="chip" class:new={s.isNew}>{s.sign < 0 ? '−' : ''}{s.street}</span>
							{/each}
						</span>
					</li>
				{/each}
			</ul>
			<div class="legend">
				<span class="chip">S001</span>
				{L.legTrain}
				<span class="chip new">S001</span>
				{L.legNew}
				{#if shownSign === 'on'}<span>{L.legMinus}</span>{/if}
			</div>
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yoursLabel={mode === 'model' ? t(lang, 'fit.current') : L.yours}
				yoursColor={mode === 'model' ? 'var(--series-2)' : undefined}
				yours={current.test}
				best={oneHot.test}
				bestLabel={fill(L.oneHot, { k: trainStreets.length })}
				higherIsBetter
				matchedText=""
				showGap={false}
				format={f3}
			/>
			<p class="note">{fill(L.trainLine, { tr: f3(current.train), te: f3(current.test) })}</p>
			<p class="subhead">{L.chartTitle}</p>
			<Chart label={L.chart} height={220} margin={{ top: 10, right: 12, bottom: 42, left: 48 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const sx = scaleLog().base(2).domain([4, 1024]).range([0, innerWidth])}
					{@const sy = scaleLinear()
						.domain([lo - 0.01, hi + 0.01])
						.nice()
						.range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} ticks={4} grid format={(v) => fmt(lang, v, 2)} />
					<AxisX
						scale={sx}
						{innerHeight}
						label={L.xAxis}
						tickValues={SIZES}
						format={(v) => String(v)}
					/>
					<RuleY value={oneHot.test} yScale={sy} {innerWidth} color="var(--series-3)" dashed />
					<RuleY value={sizeOnly.test} yScale={sy} {innerWidth} color="var(--ink-2)" dashed />
					<Line
						points={sweep.map((s) => ({ x: s.n, y: s.off.test }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-4)"
					/>
					<Line
						points={sweep.map((s) => ({ x: s.n, y: s.on.test }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-2)"
					/>
					{#each sweep as s (s.n)}
						<circle class="dot on" cx={sx(s.n)} cy={sy(s.on.test)} r="3" />
						<circle class="dot off" cx={sx(s.n)} cy={sy(s.off.test)} r="3" />
					{/each}
					<circle class="cur" cx={sx(shownN)} cy={sy(current.test)} r="8" />
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: L.legOn, color: 'var(--series-2)' },
					{ label: L.legOff, color: 'var(--series-4)' },
					{ label: L.legOneHot, color: 'var(--series-3)', dashed: true },
					{ label: L.legSize, color: 'var(--ink-2)', dashed: true }
				]}
			/>
			{#if mode === 'model'}
				<p class="note strong">
					{fill(L.best, { n: best.n, s: best.sign === 'on' ? L.on : L.off, r: f3(best.r.test) })}
				</p>
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={pythonHashing({
		sizes: rows.map((r) => r.size),
		streets: rows.map((r) => r.street),
		rents: rows.map((r) => r.rent),
		trainSize: STREET_TRAIN_SIZE,
		nFeatures: shownN,
		alternateSign: shownSign === 'on',
		alpha: ALPHA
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
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.2fr) minmax(260px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.buckets {
		min-width: 0;
		display: grid;
		gap: 0.5rem;
	}
	.subhead {
		margin: 0;
		font-size: 0.9rem;
		font-weight: 600;
	}
	.grid {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
		gap: 0.35rem;
	}
	.grid.dense {
		grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
	}
	.grid li {
		border: 1px solid var(--border);
		border-radius: 6px;
		padding: 0.25rem 0.4rem;
		font-size: 0.78rem;
	}
	.grid li.shared {
		background: var(--surface-2);
	}
	.col {
		display: block;
		color: var(--ink-2);
		font-size: 0.72rem;
	}
	.chips {
		display: flex;
		flex-wrap: wrap;
		gap: 0.2rem;
	}
	.chip {
		display: inline-block;
		padding: 0 0.25rem;
		border-radius: 4px;
		border: 1px solid var(--ink-2);
		font-variant-numeric: tabular-nums;
		font-size: 0.75rem;
		color: var(--ink);
	}
	.chip.new {
		border-style: dashed;
		color: var(--ink-2);
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 0.5rem;
		align-items: center;
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.dot.on {
		fill: var(--series-2);
	}
	.dot.off {
		fill: var(--series-4);
	}
	.cur {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.note.strong {
		color: var(--ink);
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
