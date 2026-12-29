<!--
	The same internal scores for other algorithms: K-Means, Ward and single linkage cut at k, and
	DBSCAN with its noise points (left out, kept as one cluster, or each alone). You: pick the
	method and its settings. Algorithm: every method's setting with the best silhouette on a grid,
	with its adjusted Rand index against the groups the points were drawn from.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { scoreLayouts, STOP_BOUNDS, type ScoreLayoutId } from '#lib/data/clusters.ts';
	import { adjustedRandIndex, fitKMeans, silhouette } from '#lib/ml/kmeans.ts';
	import { cutTree, linkage } from '#lib/ml/hierarchical.ts';
	import { dbscan } from '#lib/ml/dbscan.ts';
	import {
		calinskiHarabasz,
		clusterIds,
		daviesBouldin,
		matchLabels,
		withNoise,
		type NoiseMode
	} from '#lib/ml/clusterScores.ts';
	import type { Matrix } from '#lib/ml/linalg.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonAcross, type Method } from './python.ts';

	const [XB, YB] = STOP_BOUNDS;
	const color = (c: number) => `var(--series-${(c % 6) + 1})`;
	/** The search grid of the Algorithm mode (also in the Python snippet). */
	const K_GRID = [2, 3, 4, 5, 6];
	const EPS_GRID = Array.from({ length: 25 }, (_, i) => Number((0.3 + 0.05 * i).toFixed(2)));
	const MIN_GRID = [3, 4, 5, 6, 7, 8];
	const MAX_NOISE = 0.1;

	const text = {
		en: {
			exClear: 'Clear groups',
			exClose: 'Close together',
			exOutlier: 'One far point',
			exNested: 'Groups of groups',
			exMoons: 'Two moons',
			scClear: 'Three round groups, far apart: here every method can find them.',
			scClose: 'Two groups that touch.',
			scOutlier: 'Two groups and one far point in the north-east.',
			scNested: 'Four groups in two pairs.',
			scMoons: 'Two interleaving moons: only some methods can follow the curves.',
			method: 'Method',
			kmeans: 'K-Means',
			ward: 'Ward',
			single: 'Single linkage',
			dbscan: 'DBSCAN',
			k: 'Clusters (k)',
			eps: 'eps (km)',
			minSamples: 'min_samples',
			noise: 'Noise points',
			drop: 'Leave out',
			cluster: 'As one cluster',
			alone: 'Each alone',
			chart:
				'Map of the points, coloured by cluster; noise points are grey crosses. The shape of a point does not change: the scores see only the positions.',
			xAxis: 'km east',
			yAxis: 'km north',
			metric: 'Silhouette (higher is better)',
			thisOne: 'This clustering',
			truth: 'True groups',
			clusters: 'Clusters',
			noisePts: 'Noise points',
			scored: 'Points scored',
			sil: 'Silhouette ↑',
			ch: 'Calinski–Harabasz ↑',
			db: 'Davies–Bouldin ↓',
			ari: 'ARI against the true groups',
			needsTwo: 'needs two clusters',
			noiseNote: {
				drop: 'The noise points are left out: the scores judge only the points DBSCAN kept.',
				cluster:
					'The noise points count as one more cluster, label −1. This is what sklearn does if you pass DBSCAN’s labels as they are.',
				single: 'Every noise point is a cluster of its own (silhouette 0 for each).'
			},
			searchTitle: 'Each method tuned for the best silhouette',
			searchNote:
				'K-Means, Ward and single linkage: k = 2 … 6. DBSCAN: eps = 0.3 … 1.5 km in steps of 0.05, min_samples = 3 … 8. Click a row to show it on the map.',
			colMethod: 'Method',
			colSetting: 'Best setting',
			colClusters: 'Clusters',
			colNoise: 'Noise',
			colSil: 'Silhouette',
			colAri: 'ARI',
			rowDrop: 'DBSCAN, noise left out',
			rowCluster: 'DBSCAN, noise as a cluster',
			rowCapped: 'DBSCAN, left out, ≤ 10 % noise',
			show: 'Show {m} on the map'
		},
		de: {
			exClear: 'Klare Gruppen',
			exClose: 'Dicht beieinander',
			exOutlier: 'Ein ferner Punkt',
			exNested: 'Gruppen aus Gruppen',
			exMoons: 'Zwei Monde',
			scClear: 'Drei runde Gruppen, weit voneinander entfernt: Hier findet jedes Verfahren sie.',
			scClose: 'Zwei Gruppen, die sich berühren.',
			scOutlier: 'Zwei Gruppen und ein ferner Punkt im Nordosten.',
			scNested: 'Vier Gruppen in zwei Paaren.',
			scMoons: 'Zwei ineinandergreifende Monde: Nur manche Verfahren können den Bögen folgen.',
			method: 'Verfahren',
			kmeans: 'K-Means',
			ward: 'Ward',
			single: 'Single Linkage',
			dbscan: 'DBSCAN',
			k: 'Cluster (k)',
			eps: 'eps (km)',
			minSamples: 'min_samples',
			noise: 'Rauschpunkte',
			drop: 'Weglassen',
			cluster: 'Als ein Cluster',
			alone: 'Jeder allein',
			chart:
				'Karte der Punkte, eingefärbt nach Cluster; Rauschpunkte sind graue Kreuze. Die Maße sehen nur die Positionen.',
			xAxis: 'km nach Osten',
			yAxis: 'km nach Norden',
			metric: 'Silhouette (höher ist besser)',
			thisOne: 'Diese Clusterung',
			truth: 'Wahre Gruppen',
			clusters: 'Cluster',
			noisePts: 'Rauschpunkte',
			scored: 'Bewertete Punkte',
			sil: 'Silhouette ↑',
			ch: 'Calinski-Harabasz ↑',
			db: 'Davies-Bouldin ↓',
			ari: 'ARI gegen die wahren Gruppen',
			needsTwo: 'braucht zwei Cluster',
			noiseNote: {
				drop: 'Die Rauschpunkte werden weggelassen: Die Maße bewerten nur die Punkte, die DBSCAN behalten hat.',
				cluster:
					'Die Rauschpunkte zählen als ein weiterer Cluster, Label −1. Das macht sklearn, wenn du die Labels von DBSCAN unverändert übergibst.',
				single: 'Jeder Rauschpunkt ist ein eigener Cluster (Silhouette 0 für jeden).'
			},
			searchTitle: 'Jedes Verfahren auf die beste Silhouette eingestellt',
			searchNote:
				'K-Means, Ward und Single Linkage: k = 2 … 6. DBSCAN: eps = 0,3 … 1,5 km in Schritten von 0,05, min_samples = 3 … 8. Klick eine Zeile, um sie auf der Karte zu zeigen.',
			colMethod: 'Verfahren',
			colSetting: 'Beste Einstellung',
			colClusters: 'Cluster',
			colNoise: 'Rauschen',
			colSil: 'Silhouette',
			colAri: 'ARI',
			rowDrop: 'DBSCAN, Rauschen weggelassen',
			rowCluster: 'DBSCAN, Rauschen als Cluster',
			rowCapped: 'DBSCAN, weggelassen, ≤ 10 % Rauschen',
			show: '{m} auf der Karte zeigen'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	let example = $state<ScoreLayoutId>('clear');
	let mode = $state<'manual' | 'model'>('manual');
	let method = $state<Method>('dbscan');
	let k = $state(3);
	let eps = $state(0.9);
	let minSamples = $state(3);
	let noiseMode = $state<NoiseMode>('drop');
	type RowId = Method | 'dbDrop' | 'dbCluster' | 'dbCapped';
	let row = $state<RowId>('dbDrop');

	const layout = $derived(scoreLayouts[example]);
	const truth = $derived(layout.groups);
	const X = $derived<Matrix>(layout.points.map((p) => [p.x, p.y]));
	function setExample(next: ScoreLayoutId) {
		example = next;
		k = Math.max(...scoreLayouts[next].groups) + 1;
	}

	const trees = $derived({ ward: linkage(X, 'ward'), single: linkage(X, 'single') });
	function labelsOf(m: Method, opts: { k: number; eps: number; minSamples: number }): number[] {
		if (m === 'kmeans') return fitKMeans(X, opts.k, { seed: 0, nInit: 50 }).labels;
		if (m === 'dbscan') return dbscan(X, opts.eps, opts.minSamples).labels;
		return cutTree(trees[m], X.length, opts.k);
	}

	interface Params {
		method: Method;
		k: number;
		eps: number;
		minSamples: number;
	}
	interface Scored {
		labels: number[];
		noiseMode: NoiseMode;
		clusters: number;
		noise: number;
		scored: number;
		sil: number;
		ch: number;
		db: number;
		ari: number;
	}
	function score(labels: number[], nm: NoiseMode): Scored {
		const w = withNoise(X, labels, nm);
		const c = clusterIds(w.labels).length;
		const ok = c >= 2 && c < w.labels.length;
		return {
			labels,
			noiseMode: nm,
			clusters: clusterIds(labels.filter((l) => l >= 0)).length,
			noise: w.noise,
			scored: w.labels.length,
			sil: ok ? silhouette(w.X, w.labels) : NaN,
			ch: ok ? calinskiHarabasz(w.X, w.labels) : NaN,
			db: ok ? daviesBouldin(w.X, w.labels) : NaN,
			ari: adjustedRandIndex(truth, labels)
		};
	}

	const manual = $derived(
		score(labelsOf(method, { k, eps, minSamples }), method === 'dbscan' ? noiseMode : 'cluster')
	);

	/** Algorithm mode: the best silhouette of each method on its grid. */
	const rows = $derived.by(() => {
		type Cand = { params: Params; setting: string; s: Scored };
		const best = (cands: Cand[]) =>
			cands
				.filter((c) => Number.isFinite(c.s.sil))
				.reduce((a, b) => (b.s.sil > a.s.sil + 1e-12 ? b : a));
		const byK = (m: Method) =>
			best(
				K_GRID.map((kk) => ({
					params: { method: m, k: kk, eps, minSamples },
					setting: `k = ${kk}`,
					s: score(labelsOf(m, { k: kk, eps, minSamples }), 'cluster')
				}))
			);
		const db = EPS_GRID.flatMap((e) =>
			MIN_GRID.map((ms) => ({ e, ms, labels: dbscan(X, e, ms).labels }))
		);
		const dbBest = (nm: NoiseMode, cap: boolean) =>
			best(
				db
					.filter((d) => !cap || d.labels.filter((l) => l < 0).length <= MAX_NOISE * X.length)
					.map((d) => ({
						params: { method: 'dbscan' as const, k, eps: d.e, minSamples: d.ms },
						setting: `eps = ${fmt(lang, d.e, 2)}, min_samples = ${d.ms}`,
						s: score(d.labels, nm)
					}))
			);
		return [
			{ id: 'kmeans' as RowId, name: L.kmeans, ...byK('kmeans') },
			{ id: 'ward' as RowId, name: L.ward, ...byK('ward') },
			{ id: 'single' as RowId, name: L.single, ...byK('single') },
			{ id: 'dbDrop' as RowId, name: L.rowDrop, ...dbBest('drop', false) },
			{ id: 'dbCluster' as RowId, name: L.rowCluster, ...dbBest('cluster', false) },
			{ id: 'dbCapped' as RowId, name: L.rowCapped, ...dbBest('drop', true) }
		];
	});

	const shown = $derived(mode === 'manual' ? manual : rows.find((r) => r.id === row)!.s);
	const truthSil = $derived(silhouette(X, truth));

	/** Cluster colours matched to the true groups where possible; noise stays −1. */
	const colours = $derived.by(() => {
		const l = shown.labels;
		const ids = clusterIds(l.filter((v) => v >= 0)).sort((a, b) => a - b);
		const dense = l.map((v) => (v < 0 ? -1 : ids.indexOf(v)));
		if (ids.length === 0 || ids.length > 7) return dense;
		const idx = dense.map((_, i) => i).filter((i) => dense[i] >= 0);
		const matched = matchLabels(
			idx.map((i) => truth[i]),
			idx.map((i) => dense[i])
		);
		const out = dense.slice();
		idx.forEach((i, j) => (out[i] = matched[j]));
		return out;
	});

	const exampleOptions = $derived([
		{ value: 'clear' as const, label: L.exClear },
		{ value: 'close' as const, label: L.exClose },
		{ value: 'outlier' as const, label: L.exOutlier },
		{ value: 'nested' as const, label: L.exNested },
		{ value: 'moons' as const, label: L.exMoons }
	]);
	const scenario = $derived(
		{
			clear: L.scClear,
			close: L.scClose,
			outlier: L.scOutlier,
			nested: L.scNested,
			moons: L.scMoons
		}[example]
	);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const methodOptions = $derived([
		{ value: 'kmeans' as const, label: L.kmeans },
		{ value: 'ward' as const, label: L.ward },
		{ value: 'single' as const, label: L.single },
		{ value: 'dbscan' as const, label: L.dbscan }
	]);
	const noiseOptions = $derived([
		{ value: 'drop' as const, label: L.drop },
		{ value: 'cluster' as const, label: L.cluster },
		{ value: 'single' as const, label: L.alone }
	]);

	/** Two decimals; values that round to zero print as 0, not −0. */
	const f2 = (v: number) => (Number.isFinite(v) ? fmt(lang, Math.abs(v) < 0.005 ? 0 : v, 2) : '–');
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const pct = (v: number) => `${Math.round(100 * v)} %`;
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.85, 280), 400)));

	const python = $derived.by(() => {
		const r = rows.find((x) => x.id === row)!;
		const p =
			mode === 'manual'
				? { method, k, eps, minSamples, noiseMode }
				: { ...r.params, noiseMode: r.s.noiseMode };
		return pythonAcross({ points: layout.points, truth, ...p });
	});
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
		<p class="note scenario">{scenario}</p>
	</div>
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if mode === 'manual'}
			<div class="field">
				<span class="label">{L.method}</span>
				<SegmentedControl label={L.method} options={methodOptions} bind:value={method} />
			</div>
		{/if}
	</div>
	{#if mode === 'manual'}
		<div class="controls">
			{#if method === 'dbscan'}
				<Slider
					label={L.eps}
					bind:value={eps}
					min={0.3}
					max={1.5}
					step={0.05}
					format={(v) => fmt(lang, v, 2)}
				/>
				<Slider
					label={L.minSamples}
					bind:value={minSamples}
					min={3}
					max={8}
					step={1}
					format={(v) => String(v)}
				/>
				<div class="field">
					<span class="label">{L.noise}</span>
					<SegmentedControl label={L.noise} options={noiseOptions} bind:value={noiseMode} />
				</div>
			{:else}
				<Slider label={L.k} bind:value={k} min={2} max={6} step={1} format={(v) => String(v)} />
			{/if}
		</div>
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const side = Math.min(innerWidth, innerHeight)}
					{@const x = scaleLinear().domain(XB).range([0, side])}
					{@const y = scaleLinear().domain(YB).range([side, 0])}
					<AxisY scale={y} innerWidth={side} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} innerHeight={side} label={L.xAxis} format={fmtNum} />
					{#each layout.points as p, i (i)}
						{@const cx = x(p.x)}
						{@const cy = y(p.y)}
						{#if colours[i] < 0}
							<path
								class="noise"
								d="M{cx - 4},{cy - 4}L{cx + 4},{cy + 4}M{cx - 4},{cy + 4}L{cx + 4},{cy - 4}"
							/>
						{:else}
							<circle class="pt" {cx} {cy} r="5.5" style="--c: {color(colours[i])}" />
						{/if}
					{/each}
				{/snippet}
			</Chart>
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yoursLabel={L.thisOne}
				yoursColor={mode === 'model' ? 'var(--series-2)' : undefined}
				yours={Number.isFinite(shown.sil) ? shown.sil : 0}
				best={truthSil}
				bestLabel={L.truth}
				higherIsBetter
				matchedText=""
				showGap={false}
				format={f2}
			/>
			<table class="tabular scores">
				<tbody>
					<tr><th scope="row">{L.clusters}</th><td>{shown.clusters}</td></tr>
					<tr>
						<th scope="row">{L.noisePts}</th>
						<td>{shown.noise} ({pct(shown.noise / X.length)})</td>
					</tr>
					<tr><th scope="row">{L.scored}</th><td>{shown.scored} / {X.length}</td></tr>
					<tr
						><th scope="row">{L.sil}</th><td
							>{Number.isFinite(shown.sil) ? f2(shown.sil) : L.needsTwo}</td
						></tr
					>
					<tr
						><th scope="row">{L.ch}</th><td
							>{Number.isFinite(shown.ch) ? fmt(lang, shown.ch, 1) : '–'}</td
						></tr
					>
					<tr><th scope="row">{L.db}</th><td>{f2(shown.db)}</td></tr>
					<tr class="ext"><th scope="row">{L.ari}</th><td>{f2(shown.ari)}</td></tr>
				</tbody>
			</table>
			{#if shown.noise > 0}
				<p class="note">{L.noiseNote[shown.noiseMode]}</p>
			{/if}
		</div>
	</div>

	{#if mode === 'model'}
		<div class="search">
			<p class="subhead">{L.searchTitle}</p>
			<p class="note">{L.searchNote}</p>
			<div class="scroll">
				<table class="tabular rows">
					<thead>
						<tr>
							<th scope="col">{L.colMethod}</th>
							<th scope="col">{L.colSetting}</th>
							<th scope="col">{L.colClusters}</th>
							<th scope="col">{L.colNoise}</th>
							<th scope="col">{L.colSil}</th>
							<th scope="col">{L.colAri}</th>
						</tr>
					</thead>
					<tbody>
						{#each rows as r (r.id)}
							<tr class:current={r.id === row}>
								<th scope="row">
									<button
										type="button"
										class="rowbtn"
										aria-pressed={r.id === row}
										aria-label={fill(L.show, { m: r.name })}
										onclick={() => (row = r.id)}>{r.name}</button
									>
								</th>
								<td>{r.setting}</td>
								<td>{r.s.clusters}</td>
								<td>{pct(r.s.noise / X.length)}</td>
								<td>{f2(r.s.sil)}</td>
								<td>{f2(r.s.ari)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={python}
	label={lang === 'de'
		? 'Python-Code: Maße für andere Verfahren'
		: 'Python code: scores for other methods'}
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
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.controls > :global(*) {
		flex: 1 1 200px;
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
		grid-template-columns: minmax(0, 1.3fr) minmax(240px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.pt {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 1;
	}
	.noise {
		stroke: var(--ink-2);
		stroke-width: 2;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.75rem;
	}
	.subhead {
		margin: 0 0 0.25rem;
		font-size: 0.9rem;
		font-weight: 600;
	}
	table {
		border-collapse: collapse;
		font-size: 0.85rem;
		width: 100%;
	}
	th,
	td {
		text-align: right;
		padding: 0.2rem 0.4rem;
		border-bottom: 1px solid var(--border);
	}
	th:first-child {
		text-align: left;
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	.scores th {
		font-weight: normal;
	}
	tr.ext th,
	tr.ext td {
		border-top: 2px solid var(--border);
	}
	.scroll {
		overflow-x: auto;
	}
	.rows td:nth-child(2) {
		white-space: nowrap;
	}
	tr.current {
		background: var(--surface-2);
	}
	.rowbtn {
		font: inherit;
		color: var(--ink);
		background: none;
		border: none;
		padding: 0;
		text-align: left;
		cursor: pointer;
		text-decoration: underline;
		text-decoration-style: dotted;
	}
	tr.current .rowbtn {
		font-weight: 600;
		text-decoration: none;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0.25rem 0 0;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
