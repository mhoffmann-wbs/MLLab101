<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt } from '#lib/i18n/index.ts';
	import { CFTree, globalStep, summarySpread } from '#lib/ml/birch.ts';
	import { adjustedRandIndex } from '#lib/ml/kmeans.ts';
	import { lightningStrikes, strikeCellOf, STRIKE_BOUNDS } from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { pythonStream, type StreamOrder } from './python.ts';

	const [XB, YB] = STRIKE_BOUNDS;
	const ALL = lightningStrikes.map((p) => [p.x, p.y]);
	const N = ALL.length;
	const CHUNK = 50;
	const color = (i: number) => `var(--series-${(i % 10) + 1})`;
	/** Total spread of all strikes around their mean (km²), to put the hidden spread in proportion. */
	const totalSpread = (() => {
		const mx = ALL.reduce((s, p) => s + p[0], 0) / N;
		const my = ALL.reduce((s, p) => s + p[1], 0) / N;
		return ALL.reduce((s, p) => s + (p[0] - mx) ** 2 + (p[1] - my) ** 2, 0);
	})();

	const text = {
		en: {
			threshold: 'Threshold T',
			order: 'Order of the stream',
			recorded: 'As recorded',
			reversed: 'Reversed',
			westEast: 'West to east',
			groups: 'Storm cells (global step)',
			xAxis: 'km east',
			yAxis: 'km north',
			chart:
				'Map of the lightning strikes read so far, with a circle for every summary (centre and radius).',
			counter: '{m} strikes → {s} summaries',
			memory: '{k} numbers in memory instead of {p} coordinates; the tree has height {h}.',
			spread: 'Spread hidden inside the summaries: {a} km², {p} % of the total spread.',
			global:
				'Global step: Ward on the {s} centres, cut into {k} groups. Agreement with the storm cells (adjusted Rand index): {a}.',
			fewer: 'Fewer summaries than groups: every summary is its own group.',
			growth: 'Number of summaries while the strikes are read',
			growthChart:
				'Line chart of the number of summaries against the number of strikes read so far; the current position is marked.',
			read: 'strikes read',
			legStrike: 'strike',
			legGroup: 'strike (colour: its group)',
			legSummary: 'summary: centre and radius',
			pythonLabel: 'Python code: 2,000 strikes in one pass'
		},
		de: {
			threshold: 'Schwelle T',
			order: 'Reihenfolge des Stroms',
			recorded: 'Wie aufgezeichnet',
			reversed: 'Umgekehrt',
			westEast: 'Von West nach Ost',
			groups: 'Gewitterzellen (globaler Schritt)',
			xAxis: 'km nach Osten',
			yAxis: 'km nach Norden',
			chart:
				'Karte der bisher gelesenen Blitzeinschläge mit einem Kreis für jede Zusammenfassung (Zentrum und Radius).',
			counter: '{m} Einschläge → {s} Zusammenfassungen',
			memory: '{k} Zahlen im Speicher statt {p} Koordinaten; der Baum hat Höhe {h}.',
			spread: 'In den Zusammenfassungen versteckte Streuung: {a} km², {p} % der gesamten Streuung.',
			global:
				'Globaler Schritt: Ward auf den {s} Zentren, geschnitten in {k} Gruppen. Übereinstimmung mit den Gewitterzellen (Adjusted Rand Index): {a}.',
			fewer: 'Weniger Zusammenfassungen als Gruppen: Jede Zusammenfassung ist ihre eigene Gruppe.',
			growth: 'Zahl der Zusammenfassungen, während die Einschläge gelesen werden',
			growthChart:
				'Liniendiagramm der Zahl der Zusammenfassungen gegen die Zahl der bisher gelesenen Einschläge; die aktuelle Stelle ist markiert.',
			read: 'gelesene Einschläge',
			legStrike: 'Einschlag',
			legGroup: 'Einschlag (Farbe: seine Gruppe)',
			legSummary: 'Zusammenfassung: Zentrum und Radius',
			pythonLabel: 'Python-Code: 2.000 Einschläge in einem Durchgang'
		}
	};
	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	let threshold = $state(0.8);
	let order = $state<StreamOrder>('recorded');
	let k = $state(3);

	const perm = $derived.by(() => {
		const idx = ALL.map((_, i) => i);
		if (order === 'reversed') return idx.reverse();
		if (order === 'westEast') return idx.sort((a, b) => ALL[a][0] - ALL[b][0] || a - b);
		return idx;
	});
	/** One pass with sklearn's default branching factor 50: summaries every 50 strikes, counts after each. */
	const run = $derived.by(() => {
		const tree = new CFTree({ threshold, branchingFactor: 50 });
		const counts = [0];
		const checkpoints = [{ summaries: [] as ReturnType<CFTree['summaries']>, height: 1 }];
		let s = 0;
		perm.forEach((i, j) => {
			if (tree.insert(ALL[i]).action === 'new') s++;
			counts.push(s);
			if ((j + 1) % CHUNK === 0 || j === N - 1)
				checkpoints.push({ summaries: tree.summaries(), height: tree.height() });
		});
		return { counts, checkpoints };
	});
	const stepper = new Stepper({ interval: 120 });
	$effect(() => {
		stepper.load(run.checkpoints.length, { play: false });
		stepper.seek(run.checkpoints.length - 1);
	});
	$effect(() => () => stepper.pause());
	// before the first effect (prerendered page): the end of the stream
	const index = $derived(
		stepper.length
			? Math.min(stepper.index, run.checkpoints.length - 1)
			: run.checkpoints.length - 1
	);
	const read = $derived(Math.min(index * CHUNK, N));
	const shown = $derived(run.checkpoints[index]);
	const atEnd = $derived(index === run.checkpoints.length - 1);
	const global = $derived.by(() => {
		if (!atEnd) return null;
		const X = perm.map((i) => ALL[i]);
		const centres = shown.summaries.map((s) => s.centre);
		const g = globalStep(X, centres, k);
		const labels = new Array<number>(N);
		perm.forEach((i, j) => (labels[i] = g.labels[j]));
		return {
			labels,
			centreLabels: g.centreLabels,
			count: centres.length,
			ari: adjustedRandIndex(strikeCellOf, labels)
		};
	});
	const readSet = $derived(new Set(perm.slice(0, read)));
	const hidden = $derived(summarySpread(shown.summaries));

	const orderOptions = $derived([
		{ value: 'recorded' as const, label: L.recorded },
		{ value: 'reversed' as const, label: L.reversed },
		{ value: 'westEast' as const, label: L.westEast }
	]);
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.85, 300), 470)));
	const maxCount = $derived(Math.max(...run.counts, 5));
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const legendItems = $derived([
		{ label: global ? L.legGroup : L.legStrike, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legSummary, color: 'var(--ink)', kind: 'ring' as const }
	]);
</script>

<div class="panel sim">
	<div class="controls">
		<Slider
			label={L.threshold}
			bind:value={threshold}
			min={0.3}
			max={2}
			step={0.1}
			format={(v) => `${fmt(lang, v, 1)} km`}
		/>
		<div class="field">
			<span class="label">{L.order}</span>
			<SegmentedControl label={L.order} options={orderOptions} bind:value={order} />
		</div>
		<Slider label={L.groups} bind:value={k} min={1} max={6} step={1} format={(v) => String(v)} />
	</div>
	<PlayControls {stepper} />

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(XB).range([0, innerWidth])}
					{@const y = scaleLinear().domain(YB).range([innerHeight, 0])}
					{@const px = (r: number) => x(r) - x(0)}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={5} format={fmtNum} />
					{#each lightningStrikes as p, i (i)}
						{#if readSet.has(i)}
							<circle
								class="pt"
								cx={x(p.x)}
								cy={y(p.y)}
								r="1.8"
								style="--c: {global ? color(global.labels[i]) : 'var(--series-1)'}"
							/>
						{/if}
					{/each}
					{#each shown.summaries as s, j (s.id)}
						<circle
							class="disc"
							cx={x(s.centre[0])}
							cy={y(s.centre[1])}
							r={Math.max(px(s.radius), 2)}
						/>
						<circle
							class="dot"
							cx={x(s.centre[0])}
							cy={y(s.centre[1])}
							r="2.2"
							style="--c: {global ? color(global.centreLabels[j]) : 'var(--ink)'}"
						/>
					{/each}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<p class="counter tabular" role="status">
				{fill(L.counter, { m: fmtNum(read), s: shown.summaries.length })}
			</p>
			<p class="note">
				{fill(L.memory, {
					k: fmtNum(4 * shown.summaries.length),
					p: fmtNum(2 * read),
					h: shown.height
				})}
			</p>
			<p class="note">
				{fill(L.spread, {
					a: fmt(lang, hidden, 0),
					p: fmt(lang, (100 * hidden) / totalSpread, 1)
				})}
			</p>
			{#if global}
				<p class="note strong">
					{global.count < k
						? L.fewer
						: fill(L.global, { s: global.count, k, a: fmt(lang, global.ari, 2) })}
				</p>
			{/if}
			<Chart
				label={L.growthChart}
				height={170}
				margin={{ top: 10, right: 12, bottom: 34, left: 40 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const sx = scaleLinear().domain([0, N]).range([0, innerWidth])}
					{@const sy = scaleLinear().domain([0, maxCount]).nice().range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} ticks={3} format={fmtNum} grid />
					<AxisX scale={sx} {innerHeight} ticks={4} label={L.read} format={fmtNum} />
					<Line
						points={run.counts
							.filter((_, i) => i % 10 === 0 || i === N)
							.map((c, i) => ({ x: Math.min(i * 10, N), y: c }))}
						xScale={sx}
						yScale={sy}
						color="var(--series-1)"
					/>
					<circle class="cur" cx={sx(read)} cy={sy(run.counts[read])} r="5" />
				{/snippet}
			</Chart>
			<p class="note">{L.growth}</p>
		</div>
	</div>
</div>

<PythonPanel code={pythonStream({ threshold, order, k })} label={L.pythonLabel} />

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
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
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.pt {
		fill: var(--c);
		fill-opacity: 0.7;
	}
	.disc {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.2;
		stroke-opacity: 0.8;
	}
	.dot {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.cur {
		fill: var(--series-2);
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.counter {
		margin: 0;
		font-size: 1.15rem;
		font-weight: 700;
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
