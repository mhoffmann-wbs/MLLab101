<!--
	External scores: a grouping compared with known true groups. You: click points to change their
	cluster, or start from a preset (true groups, merge, split, random). Algorithm: K-Means for
	k = 2…5. Readout: contingency table, Rand index, ARI, NMI, homogeneity, completeness, and what
	random labels score on average.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { knownGroups } from '#lib/data/clusters.ts';
	import { adjustedRandIndex, fitKMeans } from '#lib/ml/kmeans.ts';
	import {
		adjustedMutualInfo,
		contingency,
		homogeneityCompleteness,
		matchLabels,
		normalizedMutualInfo,
		randIndex
	} from '#lib/ml/clusterScores.ts';
	import { createRng } from '#lib/ml/rng.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonExternal } from './python.ts';

	const MAX_CLUSTERS = 5;
	const GROUP_NAMES = ['A', 'B', 'C'];
	const DOMAIN: [number, number] = [1, 9];
	const clusterColor = (c: number) =>
		['var(--series-1)', 'var(--series-4)', 'var(--series-5)', 'var(--series-2)', 'var(--series-3)'][
			c
		];

	const text = {
		en: {
			hint: 'Click a point to move it to the next cluster (up to 5). The shape shows its true group, the colour its cluster.',
			truth: 'True groups',
			merge: 'Merge A and B',
			split: 'Split C',
			random: 'Random labels',
			k: 'K-Means clusters (k)',
			chart:
				'Map of 36 points; the shape (circle, square, triangle) is the true group, the colour the cluster. Click a point to change its cluster.',
			point: 'Point {i} of group {g}, cluster {c}. Press to move it to the next cluster.',
			xAxis: 'km east',
			yAxis: 'km north',
			tableTitle: 'True group × cluster',
			groupCol: 'true group',
			scoresTitle: 'External scores of this grouping',
			ri: 'Rand index',
			ari: 'Adjusted Rand index',
			nmi: 'Normalised mutual information',
			ami: 'Adjusted mutual information',
			hom: 'Homogeneity (each cluster one group)',
			com: 'Completeness (each group one cluster)',
			metric: 'Adjusted Rand index',
			kmeans3: 'K-Means, k = 3',
			chanceTitle: 'What random labels score on average',
			chance:
				'Line chart of the mean Rand index, normalised mutual information, adjusted Rand index and adjusted mutual information of random labels with k = 2 to 12 clusters on the same 36 points.',
			kAxis: 'number of random clusters',
			legRi: 'Rand index',
			legNmi: 'NMI',
			legAri: 'adjusted Rand index',
			legAmi: 'AMI',
			chanceNote:
				'Random labels with {k} clusters: Rand index {ri}, NMI {nmi}, adjusted Rand index {ari}, AMI {ami} on average (200 draws).'
		},
		de: {
			hint: 'Klick einen Punkt, um ihn in den nächsten Cluster zu schieben (bis zu 5). Die Form zeigt seine wahre Gruppe, die Farbe seinen Cluster.',
			truth: 'Wahre Gruppen',
			merge: 'A und B verschmelzen',
			split: 'C teilen',
			random: 'Zufällige Labels',
			k: 'K-Means-Cluster (k)',
			chart:
				'Karte von 36 Punkten; die Form (Kreis, Quadrat, Dreieck) ist die wahre Gruppe, die Farbe der Cluster. Klick einen Punkt, um seinen Cluster zu ändern.',
			point: 'Punkt {i} aus Gruppe {g}, Cluster {c}. Drücken schiebt ihn in den nächsten Cluster.',
			xAxis: 'km nach Osten',
			yAxis: 'km nach Norden',
			tableTitle: 'Wahre Gruppe × Cluster',
			groupCol: 'wahre Gruppe',
			scoresTitle: 'Externe Scores dieser Gruppierung',
			ri: 'Rand-Index',
			ari: 'Adjusted Rand Index',
			nmi: 'Normalisierte Transinformation (NMI)',
			ami: 'Adjustierte Transinformation (AMI)',
			hom: 'Homogenität (jeder Cluster eine Gruppe)',
			com: 'Vollständigkeit (jede Gruppe ein Cluster)',
			metric: 'Adjusted Rand Index',
			kmeans3: 'K-Means, k = 3',
			chanceTitle: 'Was zufällige Labels im Mittel erreichen',
			chance:
				'Liniendiagramm von mittlerem Rand-Index, normalisierter Transinformation, Adjusted Rand Index und adjustierter Transinformation zufälliger Labels mit k = 2 bis 12 Clustern auf denselben 36 Punkten.',
			kAxis: 'Anzahl zufälliger Cluster',
			legRi: 'Rand-Index',
			legNmi: 'NMI',
			legAri: 'Adjusted Rand Index',
			legAmi: 'AMI',
			chanceNote:
				'Zufällige Labels mit {k} Clustern: Rand-Index {ri}, NMI {nmi}, Adjusted Rand Index {ari}, AMI {ami} im Mittel (200 Ziehungen).'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	const pts = knownGroups.points;
	const truth = knownGroups.groups;
	const X = pts.map((p) => [p.x, p.y]);

	/** K-Means for k = 2…5, renumbered to agree with the true groups where possible. */
	const kmeansLabels: Record<number, number[]> = {};
	const kmeansFor = (k: number) =>
		(kmeansLabels[k] ??= matchLabels(truth, fitKMeans(X, k, { seed: 0, nInit: 50 }).labels));

	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(3);
	let yours = $state<number[]>([...truth]);
	let randomSeed = 1;

	const labels = $derived(mode === 'manual' ? yours : kmeansFor(k));
	const scores = $derived.by(() => {
		const hc = homogeneityCompleteness(truth, labels);
		return [
			{ name: L.ri, v: randIndex(truth, labels) },
			{ name: L.ari, v: adjustedRandIndex(truth, labels) },
			{ name: L.nmi, v: normalizedMutualInfo(truth, labels) },
			{ name: L.ami, v: adjustedMutualInfo(truth, labels) },
			{ name: L.hom, v: hc.homogeneity },
			{ name: L.com, v: hc.completeness }
		];
	});
	const table = $derived(contingency(truth, labels));
	const ariKMeans3 = adjustedRandIndex(truth, kmeansFor(3));

	function cycle(i: number) {
		if (mode !== 'manual') return;
		yours = yours.map((c, j) => (j === i ? (c + 1) % MAX_CLUSTERS : c));
	}
	function preset(kind: 'truth' | 'merge' | 'split' | 'random') {
		if (kind === 'truth') yours = [...truth];
		else if (kind === 'merge') yours = truth.map((g) => (g === 1 ? 0 : g));
		else if (kind === 'split') {
			// C (group 2) split by its median east coordinate into clusters 2 and 3
			const xs = pts.filter((_, i) => truth[i] === 2).map((p) => p.x);
			const mid = xs.sort((a, b) => a - b)[Math.floor(xs.length / 2)];
			yours = truth.map((g, i) => (g === 2 && pts[i].x >= mid ? 3 : g));
		} else {
			const rng = createRng(randomSeed++);
			yours = truth.map(() => Math.floor(rng.next() * 3));
		}
	}

	/** Mean scores of random labels with k = 2…12 clusters, 200 draws each, computed once. */
	const CHANCE_K = Array.from({ length: 11 }, (_, i) => i + 2);
	const chance = (() => {
		const rng = createRng(1);
		return CHANCE_K.map((kk) => {
			let ri = 0;
			let ari = 0;
			let nmi = 0;
			let ami = 0;
			const R = 200;
			for (let r = 0; r < R; r++) {
				const l = truth.map(() => Math.floor(rng.next() * kk));
				ri += randIndex(truth, l);
				ari += adjustedRandIndex(truth, l);
				nmi += normalizedMutualInfo(truth, l);
				ami += adjustedMutualInfo(truth, l);
			}
			return { k: kk, ri: ri / R, ari: ari / R, nmi: nmi / R, ami: ami / R };
		});
	})();
	const chance3 = chance[1];

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	/** Two decimals; values that round to zero print as 0, not −0. */
	const f2 = (v: number) => fmt(lang, Math.abs(v) < 0.005 ? 0 : v, 2);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.85, 280), 400)));
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if mode === 'model'}
			<Slider label={L.k} bind:value={k} min={2} max={5} step={1} format={(v) => String(v)} />
		{/if}
	</div>
	{#if mode === 'manual'}
		<div class="buttons">
			<Button onclick={() => preset('truth')}>{L.truth}</Button>
			<Button onclick={() => preset('merge')}>{L.merge}</Button>
			<Button onclick={() => preset('split')}>{L.split}</Button>
			<Button onclick={() => preset('random')}>{L.random}</Button>
		</div>
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const side = Math.min(innerWidth, innerHeight)}
					{@const x = scaleLinear().domain(DOMAIN).range([0, side])}
					{@const y = scaleLinear().domain(DOMAIN).range([side, 0])}
					<AxisY scale={y} innerWidth={side} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} innerHeight={side} label={L.xAxis} format={fmtNum} />
					{#each pts as p, i (i)}
						{@const cx = x(p.x)}
						{@const cy = y(p.y)}
						{#snippet marker()}
							{#if truth[i] === 0}
								<circle {cx} {cy} r="6.5" />
							{:else if truth[i] === 1}
								<rect x={cx - 6} y={cy - 6} width="12" height="12" />
							{:else}
								<path d="M{cx},{cy - 7.5}L{cx + 7},{cy + 5}L{cx - 7},{cy + 5}Z" />
							{/if}
						{/snippet}
						{#if mode === 'manual'}
							<g
								class="pt clickable"
								style="--c: {clusterColor(labels[i])}"
								role="button"
								tabindex="0"
								aria-label={fill(L.point, {
									i: i + 1,
									g: GROUP_NAMES[truth[i]],
									c: labels[i] + 1
								})}
								onclick={() => cycle(i)}
								onkeydown={(e) => {
									if (e.key === 'Enter' || e.key === ' ') {
										e.preventDefault();
										cycle(i);
									}
								}}
							>
								{@render marker()}
							</g>
						{:else}
							<g class="pt" style="--c: {clusterColor(labels[i])}">{@render marker()}</g>
						{/if}
					{/each}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="note">{L.hint}</p>{/if}
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yoursLabel={mode === 'model' ? t(lang, 'fit.current') : undefined}
				yoursColor={mode === 'model' ? 'var(--series-2)' : undefined}
				yours={scores[1].v}
				best={ariKMeans3}
				bestLabel={L.kmeans3}
				higherIsBetter
				format={f2}
			/>
			<div>
				<p class="subhead">{L.tableTitle}</p>
				<table class="tabular">
					<thead>
						<tr>
							<th scope="col">{L.groupCol}</th>
							{#each table.cols as c (c)}
								<th scope="col"
									><span class="swatch" style="--c: {clusterColor(c)}"></span>{c + 1}</th
								>
							{/each}
						</tr>
					</thead>
					<tbody>
						{#each table.rows as g, r (g)}
							<tr>
								<th scope="row">{GROUP_NAMES[g]} {['●', '■', '▲'][g]}</th>
								{#each table.table[r] as v, c (c)}
									<td class:zero={v === 0}>{v}</td>
								{/each}
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
			<div>
				<p class="subhead">{L.scoresTitle}</p>
				<table class="tabular scores">
					<tbody>
						{#each scores as s (s.name)}
							<tr>
								<th scope="row">{s.name}</th>
								<td>{f2(s.v)}</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</div>
	</div>

	<div class="chance">
		<p class="subhead">{L.chanceTitle}</p>
		<Chart label={L.chance} height={210} margin={{ top: 10, right: 16, bottom: 40, left: 44 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const sx = scaleLinear().domain([2, 12]).range([0, innerWidth])}
				{@const sy = scaleLinear().domain([-0.05, 1]).range([innerHeight, 0])}
				<AxisY scale={sy} {innerWidth} tickValues={[0, 0.25, 0.5, 0.75, 1]} grid format={f2} />
				<AxisX
					scale={sx}
					{innerHeight}
					label={L.kAxis}
					tickValues={CHANCE_K}
					format={(v) => String(v)}
				/>
				<Line
					points={chance.map((c) => ({ x: c.k, y: c.ri }))}
					xScale={sx}
					yScale={sy}
					color="var(--series-1)"
				/>
				<Line
					points={chance.map((c) => ({ x: c.k, y: c.nmi }))}
					xScale={sx}
					yScale={sy}
					color="var(--series-4)"
				/>
				<Line
					points={chance.map((c) => ({ x: c.k, y: c.ari }))}
					xScale={sx}
					yScale={sy}
					color="var(--series-5)"
				/>
				<Line
					points={chance.map((c) => ({ x: c.k, y: c.ami }))}
					xScale={sx}
					yScale={sy}
					color="var(--series-6)"
					dashed
				/>
			{/snippet}
		</Chart>
		<Legend
			items={[
				{ label: L.legRi, color: 'var(--series-1)' },
				{ label: L.legNmi, color: 'var(--series-4)' },
				{ label: L.legAri, color: 'var(--series-5)' },
				{ label: L.legAmi, color: 'var(--series-6)', dashed: true }
			]}
		/>
		<p class="note">
			{fill(L.chanceNote, {
				k: 3,
				ri: f2(chance3.ri),
				nmi: f2(chance3.nmi),
				ari: f2(chance3.ari),
				ami: f2(chance3.ami)
			})}
		</p>
	</div>
</div>

<PythonPanel
	code={pythonExternal({ points: pts, truth, labels, k: mode === 'model' ? k : 3 })}
	label={lang === 'de' ? 'Python-Code: externe Scores' : 'Python code: external scores'}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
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
		stroke-width: 1.2;
	}
	.pt.clickable {
		cursor: pointer;
	}
	.pt:focus-visible {
		outline: none;
		stroke-width: 3;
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
	td.zero {
		color: var(--ink-2);
	}
	.scores th {
		font-weight: normal;
	}
	.swatch {
		display: inline-block;
		width: 0.7em;
		height: 0.7em;
		border-radius: 50%;
		background: var(--c);
		margin-right: 0.25em;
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
