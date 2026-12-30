<!-- All seven models on the same data, side by side; a click opens one of them. -->
<script lang="ts">
	import { fmt } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import ClusterPlot from './ClusterPlot.svelte';
	import { ellipsePath } from './geometry.ts';
	import {
		clusterColor,
		MODEL_IDS,
		MODEL_NAMES,
		runModel,
		scoreLabels,
		type ModelId,
		type Settings
	} from './playground.ts';

	let {
		X,
		truth,
		settings,
		lang,
		onopen
	}: {
		X: number[][];
		truth: number[] | null;
		settings: Settings;
		lang: Lang;
		onopen: (model: ModelId) => void;
	} = $props();

	const text = {
		en: {
			ari: 'agreement',
			silhouette: 'silhouette',
			clusters: '{n} clusters',
			cluster1: '1 cluster',
			noise: '{n} noise',
			best: 'best',
			open: 'Open {m}: {s}',
			chart: 'Points coloured by the clusters {m} found.'
		},
		de: {
			ari: 'Übereinstimmung',
			silhouette: 'Silhouette',
			clusters: '{n} Cluster',
			cluster1: '1 Cluster',
			noise: '{n} Rauschen',
			best: 'am besten',
			open: '{m} öffnen: {s}',
			chart: 'Punkte, eingefärbt nach den Clustern, die {m} gefunden hat.'
		}
	};
	const L = $derived(text[lang]);
	const fill = (s: string, v: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(v[k]));

	const tiles = $derived(
		MODEL_IDS.map((model) => {
			const result = runModel(model, X, settings);
			const score = scoreLabels(X, truth, result.labels);
			const ids = new Set(result.labels.filter((l) => l >= 0));
			const noise = result.labels.filter((l) => l < 0).length;
			return { model, result, score, clusters: ids.size, noise };
		})
	);
	const bestValue = $derived(
		Math.max(...tiles.map((t) => (Number.isFinite(t.score.value) ? t.score.value : -Infinity)))
	);
	/** Only single out a winner when the models disagree. */
	const allTied = $derived(
		tiles.every((t) => Math.abs((t.score.value || 0) - (tiles[0].score.value || 0)) < 0.005)
	);
	const fmtScore = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 2) : '–');
</script>

<div class="grid">
	{#each tiles as t (t.model)}
		{@const name = MODEL_NAMES[t.model][lang]}
		{@const isBest =
			!allTied && Number.isFinite(t.score.value) && t.score.value >= bestValue - 1e-9}
		{@const summary = `${L[t.score.kind]} ${fmtScore(t.score.value)}, ${
			t.clusters === 1 ? L.cluster1 : fill(L.clusters, { n: t.clusters })
		}${t.noise ? ', ' + fill(L.noise, { n: t.noise }) : ''}`}
		<button
			type="button"
			class="tile"
			class:best={isBest}
			onclick={() => onopen(t.model)}
			aria-label={fill(L.open, { m: name, s: summary })}
		>
			<span class="head">
				<span class="name">{name}</span>
				{#if isBest}<span class="badge">{L.best}</span>{/if}
			</span>
			<ClusterPlot
				{X}
				labels={t.result.labels}
				compact
				maxHeight={260}
				label={fill(L.chart, { m: name })}
			>
				{#snippet over({ x, y })}
					{#if t.result.model === 'kmeans'}
						{#each t.result.centroids as c, i (i)}
							<circle
								class="mark"
								cx={x(c[0])}
								cy={y(c[1])}
								r="4.5"
								style="--c: {clusterColor(i)}"
							/>
						{/each}
					{:else if t.result.model === 'meanshift'}
						{#each t.result.centers as c, i (i)}
							<circle
								class="mark"
								cx={x(c[0])}
								cy={y(c[1])}
								r="4.5"
								style="--c: {clusterColor(i)}"
							/>
						{/each}
					{:else if t.result.model === 'gmm'}
						{#each t.result.ellipses as e, i (i)}
							<path class="ell" d={ellipsePath(e, x, y)} style="--c: {clusterColor(i)}" />
						{/each}
					{/if}
				{/snippet}
			</ClusterPlot>
			<span class="score">
				<span class="metric">{L[t.score.kind]}</span>
				<span class="bar" aria-hidden="true">
					<span style:width="{Math.max(0, Math.min(1, t.score.value || 0)) * 100}%"></span>
				</span>
				<span class="value">{fmtScore(t.score.value)}</span>
			</span>
			<span class="meta">
				{t.clusters === 1 ? L.cluster1 : fill(L.clusters, { n: t.clusters })}{#if t.noise}, {fill(
						L.noise,
						{ n: t.noise }
					)}{/if}
			</span>
		</button>
	{/each}
</div>

<style>
	.grid {
		display: grid;
		grid-template-columns: repeat(4, minmax(0, 1fr));
		gap: 0.75rem;
	}
	@media (max-width: 900px) {
		.grid {
			grid-template-columns: repeat(2, minmax(0, 1fr));
		}
	}
	.tile {
		display: grid;
		gap: 0.35rem;
		padding: 0.6rem;
		border: 1px solid var(--border);
		border-radius: 10px;
		background: var(--surface);
		color: var(--ink);
		font: inherit;
		text-align: left;
		cursor: pointer;
		transition:
			border-color 0.15s,
			box-shadow 0.15s,
			transform 0.15s;
	}
	.tile:hover,
	.tile:focus-visible {
		border-color: var(--accent);
		box-shadow: var(--shadow);
		transform: translateY(-1px);
	}
	.tile:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	.tile.best {
		border-color: var(--good);
	}
	.head {
		display: flex;
		justify-content: space-between;
		align-items: center;
		gap: 0.4rem;
	}
	.name {
		font-weight: 700;
	}
	.badge {
		font-size: 0.7rem;
		font-weight: 700;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--ink);
		background: color-mix(in srgb, var(--good) 22%, var(--surface));
		border-radius: 999px;
		padding: 0.05rem 0.5rem;
	}
	.score {
		display: grid;
		grid-template-columns: auto 1fr auto;
		align-items: center;
		gap: 0.4rem;
		font-size: 0.8rem;
	}
	.metric {
		color: var(--ink-2);
	}
	.bar {
		height: 6px;
		border-radius: 3px;
		background: var(--surface-2);
		overflow: hidden;
	}
	.bar span {
		display: block;
		height: 100%;
		background: var(--series-1);
	}
	.value {
		font-weight: 700;
		font-variant-numeric: tabular-nums;
	}
	.meta {
		font-size: 0.75rem;
		color: var(--ink-2);
	}
	.mark {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.ell {
		fill: none;
		stroke: var(--c);
		stroke-width: 1.5;
	}
</style>
