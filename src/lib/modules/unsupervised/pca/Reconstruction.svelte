<script lang="ts">
	import { onMount } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import { fitPca, pcaReconstruct, type PcaModel } from '#lib/ml/pca.ts';
	import { loadDigits, DIGIT_SIDE, DIGIT_PIXELS, type Digit } from '#lib/data/digits.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonDigits } from './python.ts';

	const EIGEN = 8;
	const MAX_K = DIGIT_PIXELS;
	const SIDE = DIGIT_SIDE;

	const text = {
		en: {
			k: 'Number of components k',
			other: 'Show other examples',
			loading: 'Loading the digits …',
			original: 'Original',
			rebuilt: 'Rebuilt from k components',
			eigen: 'The first components as images (blue = positive weight, orange = negative)',
			keep: '{k} of {n} components keep {s} % of the variance.',
			store: 'Each image is stored with {k} numbers instead of {n}.',
			cumChart:
				'Line chart of the cumulative share of variance kept by the first k components, with the current k marked.',
			cumAxis: 'number of components k',
			cumLabel: 'Cumulative share of variance kept',
			digit: 'Digit {d}, {what}',
			comp: 'Component {i}',
			pythonLabel: 'Python code: digit reconstruction'
		},
		de: {
			k: 'Anzahl der Komponenten k',
			other: 'Andere Beispiele zeigen',
			loading: 'Die Ziffern werden geladen …',
			original: 'Original',
			rebuilt: 'Aus k Komponenten rekonstruiert',
			eigen: 'Die ersten Komponenten als Bilder (blau = positives Gewicht, orange = negatives)',
			keep: '{k} von {n} Komponenten erhalten {s} % der Varianz.',
			store: 'Jedes Bild wird mit {k} statt {n} Zahlen gespeichert.',
			cumChart:
				'Liniendiagramm des kumulierten Varianzanteils der ersten k Komponenten, mit dem aktuellen k markiert.',
			cumAxis: 'Anzahl der Komponenten k',
			cumLabel: 'Kumulierter Anteil der erhaltenen Varianz',
			digit: 'Ziffer {d}, {what}',
			comp: 'Komponente {i}',
			pythonLabel: 'Python-Code: Ziffern rekonstruieren'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let digits = $state<Digit[]>([]);
	let model = $state<PcaModel | null>(null);
	let k = $state(5);
	let offset = $state(0);

	onMount(async () => {
		const d = await loadDigits();
		const m = fitPca(d.map((r) => r.pixels));
		digits = d;
		model = m;
	});

	const cumulative = $derived.by(() => {
		let s = 0;
		return (model?.explainedVarianceRatio ?? []).map((r) => (s += r));
	});
	const kept = $derived(cumulative[k - 1] ?? 0);

	// The (offset+1)-th example of each digit 0–9.
	const examples = $derived.by(() => {
		const out: Digit[] = [];
		for (let d = 0; d < 10; d++) {
			const all = digits.filter((x) => x.label === d);
			if (all.length) out.push(all[offset % all.length]);
		}
		return out;
	});
	const rebuilt = $derived(
		model && examples.length
			? pcaReconstruct(
					model,
					examples.map((e) => e.pixels),
					k
				)
			: []
	);

	const clamp = (v: number) => Math.min(16, Math.max(0, v));
	const grey = (v: number) => clamp(v) / 16;
	const pct = (v: number) => fmt(lang, v * 100, 1);
	const curve = $derived(cumulative.map((v, i) => ({ x: i + 1, y: v * 100 })));

	/** Diverging cell: blue for positive, orange for negative, opacity by magnitude. */
	function diverge(v: number, max: number) {
		const a = Math.min(1, Math.abs(v) / max);
		return { fill: v >= 0 ? 'var(--series-1)' : 'var(--series-2)', opacity: a };
	}
</script>

{#snippet tile(
	values: number[],
	color: (v: number) => { fill: string; opacity: number },
	label: string
)}
	<svg class="tile" viewBox="0 0 {SIDE} {SIDE}" role="img" aria-label={label}>
		<rect width={SIDE} height={SIDE} class="bg" />
		{#each values as v, i (i)}
			{@const c = color(v)}
			<rect
				x={i % SIDE}
				y={Math.floor(i / SIDE)}
				width="1.02"
				height="1.02"
				fill={c.fill}
				opacity={c.opacity}
			/>
		{/each}
	</svg>
{/snippet}

<div class="panel sim">
	<div class="controls">
		<Slider label={L.k} bind:value={k} min={1} max={MAX_K} step={1} format={(v) => String(v)} />
		<div class="buttons">
			<Button onclick={() => (offset += 1)} disabled={!model}>{L.other}</Button>
		</div>
	</div>

	{#if !model}
		<p class="note">{L.loading}</p>
	{:else}
		<div class="rows">
			<p class="rowlabel">{L.original}</p>
			<div class="strip">
				{#each examples as e, i (i)}
					{@render tile(
						e.pixels,
						(v) => ({ fill: 'var(--ink)', opacity: grey(v) }),
						fill(L.digit, { d: e.label, what: L.original })
					)}
				{/each}
			</div>
			<p class="rowlabel">{L.rebuilt}</p>
			<div class="strip">
				{#each rebuilt as r, i (i)}
					{@render tile(
						r,
						(v) => ({ fill: 'var(--ink)', opacity: grey(v) }),
						fill(L.digit, { d: examples[i].label, what: L.rebuilt })
					)}
				{/each}
			</div>
		</div>

		<div class="main">
			<div class="readout">
				<p class="keep tabular">{fill(L.keep, { k, n: MAX_K, s: pct(kept) })}</p>
				<p class="note">{fill(L.store, { k, n: MAX_K })}</p>
				<Chart
					label={L.cumChart}
					height={190}
					margin={{ top: 10, right: 14, bottom: 36, left: 48 }}
				>
					{#snippet children({ innerWidth, innerHeight })}
						{@const sx = scaleLinear().domain([1, MAX_K]).range([0, innerWidth])}
						{@const sy = scaleLinear().domain([0, 100]).range([innerHeight, 0])}
						<AxisY scale={sy} {innerWidth} ticks={4} grid format={(v) => `${v} %`} />
						<AxisX
							scale={sx}
							{innerHeight}
							tickValues={[1, 50, 100, 150, MAX_K]}
							label={L.cumAxis}
						/>
						<Line points={curve} xScale={sx} yScale={sy} color="var(--series-1)" />
						<line class="marker" x1={sx(k)} x2={sx(k)} y1={0} y2={innerHeight} />
						<circle class="mark" cx={sx(k)} cy={sy(kept * 100)} r="5.5" />
					{/snippet}
				</Chart>
				<p class="note">{L.cumLabel}</p>
			</div>
			<div class="eigen">
				<p class="rowlabel">{L.eigen}</p>
				<div class="eigengrid">
					{#each model.components.slice(0, EIGEN) as c, i (i)}
						{@const max = Math.max(...c.map(Math.abs))}
						<figure>
							{@render tile(c, (v) => diverge(v, max), fill(L.comp, { i: i + 1 }))}
							<figcaption class="tabular">
								PC{i + 1} · {pct(model.explainedVarianceRatio[i])} %
							</figcaption>
						</figure>
					{/each}
				</div>
			</div>
		</div>
	{/if}
</div>

<PythonPanel code={pythonDigits({ k })} label={L.pythonLabel} />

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
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.rowlabel {
		margin: 0 0 0.25rem;
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.rows {
		display: grid;
	}
	.strip {
		display: grid;
		grid-template-columns: repeat(10, minmax(0, 1fr));
		gap: 0.3rem;
		margin-bottom: 0.6rem;
	}
	.tile {
		display: block;
		width: 100%;
		height: auto;
		border-radius: 3px;
		border: 1px solid var(--border, var(--axis));
	}
	.bg {
		fill: var(--surface);
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.readout {
		display: grid;
		gap: 0.4rem;
		min-width: 0;
	}
	.keep {
		margin: 0;
		font-weight: 700;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.eigengrid {
		display: grid;
		grid-template-columns: repeat(4, minmax(0, 1fr));
		gap: 0.5rem;
	}
	figure {
		margin: 0;
	}
	figcaption {
		font-size: 0.75rem;
		color: var(--ink-2);
		text-align: center;
		margin-top: 0.15rem;
	}
	.marker {
		stroke: var(--ink-2);
		stroke-dasharray: 3 3;
	}
	.mark {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
