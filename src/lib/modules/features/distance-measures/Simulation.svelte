<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { flats } from '#lib/data/features.ts';
	import { knnRegressLoo } from '#lib/ml/features.ts';
	import { standardize } from '#lib/ml/linear.ts';
	import { metricFn, neighbors, type Metric } from '#lib/ml/knn.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { reachPath } from './shape.ts';
	import { python } from './python.ts';

	const K = 5;
	/** A draw of the flats on which the measures behave as they do on average (see PLAN.md). */
	const SEED = 36;
	/** Query flats where Euclidean, Manhattan and Chebyshev pick different neighbours. */
	const QUERIES = [18, 29, 23, 19, 25, 24, 20, 12];
	const METRICS: Metric[] = ['euclidean', 'manhattan', 'chebyshev', 'minkowski', 'cosine'];

	const text = {
		en: {
			measure: 'Distance measure',
			names: {
				euclidean: 'Euclidean',
				manhattan: 'Manhattan',
				chebyshev: 'Chebyshev',
				minkowski: 'Minkowski',
				cosine: 'Cosine'
			},
			p: 'Minkowski p',
			nextQuery: 'Another query flat',
			clear: 'Clear picks',
			sizeAxis: 'Size (m², standardised)',
			distAxis: 'Distance to the centre (km, standardised)',
			chart:
				'Scatter plot of 40 flats by standardised size and distance to the centre, one unit equally long on both axes; dot size shows the rent. One flat is the query. A dashed shape marks every point as far from it as the 5th neighbour under the chosen distance measure.',
			flat: 'Flat: {size} m², {dist} km, rent {rent} €.',
			flatPick: 'Click to pick or drop it.',
			flatQuery: 'Click to make it the query.',
			legFlats: 'flats (size = rent)',
			legQuery: 'query flat',
			legPicks: 'your picks',
			legNb: '5 nearest',
			legMean: 'average flat',
			hintYou:
				'Click the five flats you think are nearest to the black query flat under this measure. The dashed line runs through your farthest pick: every flat inside it is at least as close.',
			hintModel:
				'Click any flat to make it the query. Press play to grow the shape until it holds five flats.',
			hintCos:
				'Cosine only compares directions from the average flat (+), so its shape is a wedge.',
			queryTitle: 'Query flat',
			queryInfo: '{size} m², {dist} km from the centre',
			picksTitle: 'Your picks: {n} of 5',
			full: 'You already have five. Click one of them to drop it first.',
			colFlat: 'flat',
			colDist: 'distance',
			flatRow: '{size} m², {dist} km',
			score: 'Total distance to the 5 flats',
			yoursLabel: 'Your picks',
			bestLabel: '5 nearest',
			hits: '{n} of your 5 are among the 5 nearest.',
			nearestTitle: 'Nearest flats ({n} of 5)',
			predicted: 'Predicted rent (mean of the 5)',
			actual: 'Actual rent',
			off: 'off by {d} €',
			shared: '{n} of these 5 are also among the 5 Euclidean neighbours.',
			errTitle: 'Leave-one-out RMSE of 5-NN for each measure (€)',
			errNote:
				'Each flat is predicted from its 5 nearest among the 39 others. The first four measures land within a few euros of each other; cosine ignores how far a flat lies from the average and pays for it.'
		},
		de: {
			measure: 'Abstandsmaß',
			names: {
				euclidean: 'Euklidisch',
				manhattan: 'Manhattan',
				chebyshev: 'Tschebyschow',
				minkowski: 'Minkowski',
				cosine: 'Kosinus'
			},
			p: 'Minkowski-p',
			nextQuery: 'Andere Anfrage-Wohnung',
			clear: 'Auswahl löschen',
			sizeAxis: 'Fläche (m², standardisiert)',
			distAxis: 'Entfernung zum Zentrum (km, standardisiert)',
			chart:
				'Streudiagramm von 40 Wohnungen nach standardisierter Fläche und Entfernung zum Zentrum, eine Einheit auf beiden Achsen gleich lang; die Punktgröße zeigt die Miete. Eine Wohnung ist die Anfrage. Eine gestrichelte Form markiert alle Punkte, die unter dem gewählten Abstandsmaß so weit entfernt sind wie der 5. Nachbar.',
			flat: 'Wohnung: {size} m², {dist} km, Miete {rent} €.',
			flatPick: 'Klick wählt sie aus oder ab.',
			flatQuery: 'Klick macht sie zur Anfrage.',
			legFlats: 'Wohnungen (Größe = Miete)',
			legQuery: 'Anfrage-Wohnung',
			legPicks: 'deine Auswahl',
			legNb: '5 nächste',
			legMean: 'Durchschnittswohnung',
			hintYou:
				'Klick die fünf Wohnungen an, die unter diesem Maß deiner Meinung nach am nächsten an der schwarzen Anfrage-Wohnung liegen. Die gestrichelte Linie läuft durch deine entfernteste Wahl: Jede Wohnung darin ist mindestens so nah.',
			hintModel:
				'Klick auf eine Wohnung, um sie zur Anfrage zu machen. Mit „Abspielen“ wächst die Form, bis sie fünf Wohnungen enthält.',
			hintCos:
				'Der Kosinus vergleicht nur Richtungen von der Durchschnittswohnung (+) aus, deshalb ist seine Form ein Keil.',
			queryTitle: 'Anfrage-Wohnung',
			queryInfo: '{size} m², {dist} km vom Zentrum',
			picksTitle: 'Deine Auswahl: {n} von 5',
			full: 'Du hast schon fünf. Klick zuerst eine davon an, um sie abzuwählen.',
			colFlat: 'Wohnung',
			colDist: 'Abstand',
			flatRow: '{size} m², {dist} km',
			score: 'Summe der Abstände zu den 5 Wohnungen',
			yoursLabel: 'Deine Auswahl',
			bestLabel: '5 nächste',
			hits: '{n} deiner 5 gehören zu den 5 nächsten.',
			nearestTitle: 'Nächste Wohnungen ({n} von 5)',
			predicted: 'Vorhergesagte Miete (Mittel der 5)',
			actual: 'Tatsächliche Miete',
			off: 'daneben um {d} €',
			shared: '{n} dieser 5 gehören auch zu den 5 euklidischen Nachbarn.',
			errTitle: 'Leave-one-out-RMSE von 5-NN für jedes Maß (€)',
			errNote:
				'Jede Wohnung wird aus ihren 5 nächsten unter den 39 anderen vorhergesagt. Die ersten vier Maße liegen wenige Euro auseinander; der Kosinus ignoriert, wie weit eine Wohnung vom Durchschnitt entfernt ist, und zahlt dafür.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const data = flats(SEED);
	const X = data.map((f) => [f.size, f.distance]);
	const y = data.map((f) => f.rent);
	const std = standardize(X);
	const Z = std.Z;
	const rentLo = Math.min(...y);
	const rentHi = Math.max(...y);

	let mode = $state<'manual' | 'model'>('manual');
	let metric = $state<Metric>('euclidean');
	let p = $state(3);
	let qi = $state(0);
	let picks = $state<number[]>([]);
	let fullNote = $state(false);
	let query = $state(QUERIES[0]);
	const stepper = new Stepper({ interval: 450 });
	$effect(() => () => stepper.pause());

	const dist = $derived(metricFn(metric, p));
	const nbs = $derived(neighbors(Z, Z[query], K, query, dist));
	const euclidSet = $derived(new Set(neighbors(Z, Z[query], K, query).map((b) => b.index)));
	const step = $derived(mode === 'model' ? stepper.index : K);
	const shown = $derived(nbs.slice(0, step));
	const shownSet = $derived(new Set(shown.map((b) => b.index)));
	const pickSet = $derived(new Set(picks));
	const pickDist = $derived(
		picks
			.map((i) => ({ index: i, distance: dist(Z[i], Z[query]) }))
			.sort((a, b) => a.distance - b.distance)
	);
	const yourTotal = $derived(pickDist.reduce((s, b) => s + b.distance, 0));
	const bestTotal = $derived(nbs.reduce((s, b) => s + b.distance, 0));
	const nbSet = $derived(new Set(nbs.map((b) => b.index)));
	const hits = $derived(picks.filter((i) => nbSet.has(i)).length);
	const radius = $derived(
		mode === 'manual'
			? pickDist.length
				? pickDist[pickDist.length - 1].distance
				: 0
			: step > 0
				? nbs[step - 1].distance
				: 0
	);
	const predicted = $derived(nbs.reduce((a, b) => a + y[b.index], 0) / K);

	/** LOO RMSE per measure; Minkowski follows your p. */
	const fixedErr = Object.fromEntries(
		(['euclidean', 'manhattan', 'chebyshev', 'cosine'] as const).map((m) => [
			m,
			knnRegressLoo(Z, y, K, metricFn(m)).rmse
		])
	) as Record<Exclude<Metric, 'minkowski'>, number>;
	const minkErr = $derived(knnRegressLoo(Z, y, K, metricFn('minkowski', p)).rmse);
	const errors = $derived(
		METRICS.map((m) => ({ m, rmse: m === 'minkowski' ? minkErr : fixedErr[m] }))
	);
	const errMax = $derived(Math.max(...errors.map((e) => e.rmse)));

	function setMode(v: 'manual' | 'model') {
		mode = v;
		fullNote = false;
		if (v === 'model') {
			stepper.load(K + 1, { play: false });
			stepper.seek(K);
		} else stepper.pause();
	}
	function setQuery(i: number) {
		query = i;
		picks = [];
		fullNote = false;
		if (mode === 'model') stepper.seek(K);
	}
	function nextQuery() {
		qi = (qi + 1) % QUERIES.length;
		setQuery(QUERIES[qi]);
	}
	function clickFlat(i: number) {
		if (mode === 'model') {
			if (i !== query) setQuery(i);
			return;
		}
		if (i === query) return;
		if (pickSet.has(i)) {
			picks = picks.filter((j) => j !== i);
			fullNote = false;
		} else if (picks.length < K) {
			picks = [...picks, i];
			fullNote = false;
		} else fullNote = true;
	}
	function reset() {
		stepper.pause();
		metric = 'euclidean';
		p = 3;
		qi = 0;
		setQuery(QUERIES[0]);
	}

	const fmtD = (v: number) =>
		v.toLocaleString(lang, { minimumSignificantDigits: 3, maximumSignificantDigits: 3 });
	const fmtEur = (v: number) => fmt(lang, v, 0);
	const flatRow = (i: number) => fill(L.flatRow, { size: X[i][0], dist: fmt(lang, X[i][1], 1) });

	// Equal aspect: one standardised unit is equally long on both axes.
	const SPAN = 4.2;
	function domains(w: number, h: number) {
		const k = Math.min(w / SPAN, h / SPAN);
		return {
			x: [-w / k / 2, w / k / 2] as [number, number],
			y: [-h / k / 2, h / k / 2] as [number, number]
		};
	}
	const toZ = (v: number, j: number) => (v - std.mean[j]) / std.sd[j];
	const fromZ = (z: number, j: number) => z * std.sd[j] + std.mean[j];
	const ticksFor = (j: number, d: [number, number], values: number[]) =>
		values.map((v) => toZ(v, j)).filter((z) => z >= d[0] && z <= d[1]);

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.85, 300), 460)));
	const uid = $props.id();

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const metricOptions = $derived(METRICS.map((m) => ({ value: m, label: L.names[m] })));
	const legendItems = $derived([
		{ label: L.legFlats, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legQuery, color: 'var(--ink)', kind: 'dot' as const },
		mode === 'manual'
			? { label: L.legPicks, color: 'var(--series-3)', kind: 'ring' as const }
			: { label: L.legNb, color: 'var(--series-2)', kind: 'ring' as const },
		...(metric === 'cosine' ? [{ label: L.legMean, color: 'var(--ink-2)' }] : [])
	]);
	const radiusOf = (r: number) => 3.5 + (4 * (r - rentLo)) / (rentHi - rentLo);
	const kw = $derived(metric === 'minkowski' ? { metric, p: Number(p.toFixed(1)) } : { metric });
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl
			label={t(lang, 'fit.mode')}
			options={modeOptions}
			bind:value={() => mode, setMode}
		/>
	</div>

	<div class="field">
		<span class="label">{L.measure}</span>
		<SegmentedControl label={L.measure} options={metricOptions} bind:value={metric} />
	</div>

	<div class="controls">
		{#if metric === 'minkowski'}
			<div class="slider">
				<Slider
					label={L.p}
					bind:value={p}
					min={1}
					max={10}
					step={0.1}
					format={(v) => fmt(lang, v, 1)}
				/>
			</div>
		{/if}
		<div class="buttons">
			<Button onclick={nextQuery}>{L.nextQuery}</Button>
			{#if mode === 'manual'}
				<Button onclick={() => ((picks = []), (fullNote = false))} disabled={picks.length === 0}
					>{L.clear}</Button
				>
			{/if}
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	</div>

	{#if mode === 'model'}<PlayControls {stepper} />{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={L.chart}
				height={chartHeight}
				margin={{ top: 12, right: 12, bottom: 44, left: 52 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const dom = domains(innerWidth, innerHeight)}
					{@const x = scaleLinear().domain(dom.x).range([0, innerWidth])}
					{@const yS = scaleLinear().domain(dom.y).range([innerHeight, 0])}
					<clipPath id="{uid}-clip">
						<rect width={innerWidth} height={innerHeight} />
					</clipPath>
					<AxisY
						scale={yS}
						{innerWidth}
						label={L.distAxis}
						tickValues={ticksFor(1, dom.y, [0, 3, 6, 9, 12, 15])}
						format={(z) => fmt(lang, fromZ(z, 1), 0)}
						grid
					/>
					<AxisX
						scale={x}
						{innerHeight}
						label={L.sizeAxis}
						tickValues={ticksFor(0, dom.x, [20, 40, 60, 80, 100, 120, 140])}
						format={(z) => fmt(lang, fromZ(z, 0), 0)}
					/>
					<g clip-path="url(#{uid}-clip)">
						{#if radius > 0}
							<path
								class="reach"
								class:you={mode === 'manual'}
								d={reachPath(metric, p, Z[query], radius, x, yS)}
							/>
						{/if}
						{#if metric === 'cosine'}
							<line
								class="ray"
								x1={x(0)}
								y1={yS(0)}
								x2={x(Z[query][0] * 40)}
								y2={yS(Z[query][1] * 40)}
							/>
						{/if}
					</g>
					{#if metric === 'cosine'}
						<path class="origin" d="M{x(0) - 6},{yS(0)}h12M{x(0)},{yS(0) - 6}v12" />
					{/if}
					{#if mode === 'model'}
						{#each shown as b (b.index)}
							<line
								class="link"
								x1={x(Z[query][0])}
								y1={yS(Z[query][1])}
								x2={x(Z[b.index][0])}
								y2={yS(Z[b.index][1])}
							/>
						{/each}
					{/if}
					{#each data as f, i (i)}
						<g
							class="flat"
							role="button"
							tabindex="0"
							aria-label="{fill(L.flat, {
								size: f.size,
								dist: fmt(lang, f.distance, 1),
								rent: f.rent
							})} {mode === 'manual' ? L.flatPick : L.flatQuery}"
							aria-pressed={mode === 'manual' ? pickSet.has(i) : i === query}
							onclick={() => clickFlat(i)}
							onkeydown={(e) => {
								if (e.key === 'Enter' || e.key === ' ') {
									e.preventDefault();
									clickFlat(i);
								}
							}}
						>
							<circle class="hit" cx={x(Z[i][0])} cy={yS(Z[i][1])} r="11" />
							{#if mode === 'manual' ? pickSet.has(i) : shownSet.has(i)}
								<circle
									class="ring"
									class:you={mode === 'manual'}
									cx={x(Z[i][0])}
									cy={yS(Z[i][1])}
									r={radiusOf(f.rent) + 4}
								/>
							{/if}
							<circle
								class="pt"
								class:q={i === query}
								cx={x(Z[i][0])}
								cy={yS(Z[i][1])}
								r={i === query ? Math.max(7, radiusOf(f.rent)) : radiusOf(f.rent)}
							/>
						</g>
					{/each}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
			<p class="hint">
				{mode === 'manual' ? L.hintYou : L.hintModel}
				{#if metric === 'cosine'}{L.hintCos}{/if}
			</p>
		</div>

		<div class="readout">
			<div class="stat">
				<p class="label">{L.queryTitle}</p>
				<p class="eq">
					{fill(L.queryInfo, { size: X[query][0], dist: fmt(lang, X[query][1], 1) })}
				</p>
			</div>

			{#if mode === 'manual'}
				<div>
					<p class="label">{fill(L.picksTitle, { n: picks.length })}</p>
					{#if pickDist.length}
						<table class="tabular">
							<thead>
								<tr><th scope="col">{L.colFlat}</th><th scope="col">{L.colDist}</th></tr>
							</thead>
							<tbody>
								{#each pickDist as b (b.index)}
									<tr><th scope="row">{flatRow(b.index)}</th><td>{fmtD(b.distance)}</td></tr>
								{/each}
							</tbody>
						</table>
					{/if}
					{#if fullNote}<p class="note" role="status">{L.full}</p>{/if}
				</div>
				{#if picks.length === K}
					<Scoreboard
						metric={L.score}
						yours={yourTotal}
						yoursLabel={L.yoursLabel}
						best={bestTotal}
						bestLabel={L.bestLabel}
						format={fmtD}
						tolerance={1e-9}
					/>
					<p class="note">{fill(L.hits, { n: hits })}</p>
				{/if}
			{:else}
				<div>
					<p class="label">{fill(L.nearestTitle, { n: step })}</p>
					<table class="tabular">
						<thead>
							<tr><th scope="col">{L.colFlat}</th><th scope="col">{L.colDist}</th></tr>
						</thead>
						<tbody>
							{#each shown as b (b.index)}
								<tr><th scope="row">{flatRow(b.index)}</th><td>{fmtD(b.distance)}</td></tr>
							{/each}
						</tbody>
					</table>
					{#if step === K}
						<p class="note tabular">
							{L.predicted}: <strong>{fmtEur(predicted)} €</strong><br />
							{L.actual}: <strong>{fmtEur(y[query])} €</strong>
							({fill(L.off, { d: fmtEur(Math.abs(predicted - y[query])) })})
						</p>
						{#if metric !== 'euclidean'}
							<p class="note">
								{fill(L.shared, { n: nbs.filter((b) => euclidSet.has(b.index)).length })}
							</p>
						{/if}
					{/if}
				</div>
				<div>
					<p class="label">{L.errTitle}</p>
					<ul class="bars">
						{#each errors as e (e.m)}
							<li class:sel={e.m === metric}>
								<span class="name"
									>{L.names[e.m]}{e.m === 'minkowski' ? ` (p = ${fmt(lang, p, 1)})` : ''}</span
								>
								<span class="track"
									><span class="bar" style="width: {(100 * e.rmse) / errMax}%"></span></span
								>
								<span class="val tabular">{fmtEur(e.rmse)}</span>
							</li>
						{/each}
					</ul>
					<p class="note">{L.errNote}</p>
				</div>
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={python({
		size: data.map((f) => f.size),
		distance: data.map((f) => f.distance),
		rent: y,
		kw,
		query,
		picks: mode === 'manual' ? picks : []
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
	.slider {
		flex: 0 1 280px;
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
		grid-template-columns: minmax(0, 1.4fr) minmax(240px, 1fr);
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
	.flat {
		cursor: pointer;
		outline: none;
	}
	.hit {
		fill: transparent;
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.pt.q {
		fill: var(--ink);
		stroke: var(--surface);
		stroke-width: 2;
	}
	.ring {
		fill: none;
		stroke: var(--series-2);
		stroke-width: 2.5;
	}
	.ring.you {
		stroke: var(--series-3);
	}
	.flat:focus-visible .pt {
		stroke: var(--accent);
		stroke-width: 3;
	}
	.reach {
		fill: color-mix(in srgb, var(--series-2) 10%, transparent);
		stroke: var(--series-2);
		stroke-width: 1.5;
		stroke-dasharray: 5 4;
	}
	.reach.you {
		fill: color-mix(in srgb, var(--series-3) 10%, transparent);
		stroke: var(--series-3);
	}
	.ray {
		stroke: var(--ink-2);
		stroke-width: 1;
		stroke-dasharray: 2 3;
	}
	.origin {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.link {
		stroke: var(--ink-2);
		stroke-width: 1.2;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.75rem;
	}
	.eq {
		font-weight: 700;
		margin: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0.3rem 0 0;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.85rem;
		margin-top: 0.25rem;
	}
	th,
	td {
		padding: 0.2rem 0.4rem;
		text-align: right;
		border-bottom: 1px solid var(--border);
	}
	th[scope='row'],
	thead th:first-child {
		text-align: left;
		font-weight: 500;
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	.bars {
		list-style: none;
		margin: 0.35rem 0 0;
		padding: 0;
		display: grid;
		gap: 0.3rem;
		font-size: 0.85rem;
	}
	.bars li {
		display: grid;
		grid-template-columns: minmax(7.5rem, auto) 1fr 2.5rem;
		align-items: center;
		gap: 0.5rem;
		color: var(--ink-2);
	}
	.bars li.sel {
		color: var(--ink);
		font-weight: 600;
	}
	.track {
		display: block;
		height: 0.6rem;
		background: color-mix(in srgb, var(--ink) 8%, transparent);
		border-radius: 3px;
	}
	.bar {
		display: block;
		height: 100%;
		border-radius: 3px;
		background: var(--ink-2);
	}
	.sel .bar {
		background: var(--series-2);
	}
	.val {
		text-align: right;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
