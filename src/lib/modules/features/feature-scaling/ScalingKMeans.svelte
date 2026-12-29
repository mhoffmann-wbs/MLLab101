<script lang="ts">
	import { scaleLinear, scaleLog } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { placedFlats } from '#lib/data/features.ts';
	import { adjustedRandIndex, fitKMeans } from '#lib/ml/kmeans.ts';
	import { matchLabels } from '#lib/ml/clusterScores.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { kmeansScalingPython } from './python.ts';

	const LOG_MIN = -1;
	const LOG_MAX = 3;
	const FIT = { seed: 0, nInit: 50 };
	const SIZE_DOMAIN: [number, number] = [30, 140];
	const DIST_DOMAIN: [number, number] = [0, 10.5];
	const clusterColor = (c: number) => (c === 0 ? 'var(--series-1)' : 'var(--series-4)');

	const text = {
		en: {
			s: 'Multiply the distance by s',
			presetKm: 'km (s = 1)',
			presetM: 'metres (s = 1000)',
			presetStd: 'StandardScaler',
			presetMm: 'MinMaxScaler',
			sizeAxis: 'Size (m²)',
			distAxis: 'Distance to the centre (km)',
			chart:
				'Scatter plot of 60 flats by size and distance to the centre, coloured by the K-Means cluster for the chosen s, with the two cluster centres and the dashed border between the clusters.',
			legA: 'cluster A',
			legB: 'cluster B',
			legCentre: 'cluster centre',
			legBorder: 'border between the clusters',
			bySize: 'K-Means splits the flats by size: small against large, centre and suburb mixed.',
			byPlace: 'K-Means splits the flats by location: centre against suburb.',
			ari: 'Agreement with centre and suburb (adjusted Rand index): {a}',
			curveTitle: 'Agreement for every s',
			curve:
				'Line chart of the adjusted Rand index between the K-Means clusters and centre/suburb for every s on a log axis, with markers for your s, StandardScaler and MinMaxScaler.',
			sAxis: 's (m² per km, log scale)',
			markYours: 'yours',
			markStd: 'StandardScaler',
			markMm: 'MinMaxScaler',
			flip: 'The clusters flip from size to location at s ≈ {s}. StandardScaler sits at {std}, MinMaxScaler at {mm}.',
			pythonLabel: 'Python code: scaling and K-Means'
		},
		de: {
			s: 'Entfernung mal s',
			presetKm: 'km (s = 1)',
			presetM: 'Meter (s = 1000)',
			presetStd: 'StandardScaler',
			presetMm: 'MinMaxScaler',
			sizeAxis: 'Fläche (m²)',
			distAxis: 'Entfernung zum Zentrum (km)',
			chart:
				'Streudiagramm von 60 Wohnungen nach Fläche und Entfernung zum Zentrum, eingefärbt nach dem K-Means-Cluster für das gewählte s, mit den beiden Clusterzentren und der gestrichelten Grenze zwischen den Clustern.',
			legA: 'Cluster A',
			legB: 'Cluster B',
			legCentre: 'Clusterzentrum',
			legBorder: 'Grenze zwischen den Clustern',
			bySize:
				'K-Means teilt die Wohnungen nach Fläche: klein gegen groß, Zentrum und Vorort gemischt.',
			byPlace: 'K-Means teilt die Wohnungen nach Lage: Zentrum gegen Vorort.',
			ari: 'Übereinstimmung mit Zentrum und Vorort (Adjusted Rand Index): {a}',
			curveTitle: 'Übereinstimmung für jedes s',
			curve:
				'Liniendiagramm des Adjusted Rand Index zwischen den K-Means-Clustern und Zentrum/Vorort für jedes s auf einer logarithmischen Achse, mit Markierungen für dein s, den StandardScaler und den MinMaxScaler.',
			sAxis: 's (m² pro km, log. Skala)',
			markYours: 'deins',
			markStd: 'StandardScaler',
			markMm: 'MinMaxScaler',
			flip: 'Die Cluster kippen bei s ≈ {s} von Fläche zu Lage. Der StandardScaler liegt bei {std}, der MinMaxScaler bei {mm}.',
			pythonLabel: 'Python-Code: Skalierung und K-Means'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));

	const flats = placedFlats();
	const area = flats.map((f) => f.area);
	const X = flats.map((f) => [f.size, f.distance]);
	const sd = (col: number[]) => {
		const m = col.reduce((a, b) => a + b, 0) / col.length;
		return Math.sqrt(col.reduce((a, b) => a + (b - m) ** 2, 0) / col.length);
	};
	const range = (col: number[]) => Math.max(...col) - Math.min(...col);
	const sizes = X.map((r) => r[0]);
	const dists = X.map((r) => r[1]);
	/** The s that StandardScaler and MinMaxScaler amount to: ratio of standard deviations / ranges. */
	const sStd = sd(sizes) / sd(dists);
	const sMm = range(sizes) / range(dists);

	function cluster(s: number) {
		const fit = fitKMeans(
			X.map(([a, b]) => [a, s * b]),
			2,
			FIT
		);
		const labels = matchLabels(area, fit.labels);
		// Centres in the scaled space, renumbered like the labels
		const centres: number[][] = [];
		fit.labels.forEach((l, i) => (centres[labels[i]] = fit.centroids[l]));
		return { labels, centres, ari: adjustedRandIndex(area, fit.labels) };
	}

	/** Agreement on a grid of s, computed once. */
	const curve = Array.from({ length: 81 }, (_, i) => {
		const logS = LOG_MIN + (i * (LOG_MAX - LOG_MIN)) / 80;
		return { x: 10 ** logS, y: cluster(10 ** logS).ari };
	});
	/** Where the clusters flip, by bisection between the last grid point on size and the first on location. */
	const flipS = (() => {
		const j = curve.findIndex((p) => p.y > 0.5);
		let lo = Math.log10(curve[j - 1].x);
		let hi = Math.log10(curve[j].x);
		for (let n = 0; n < 12; n++) {
			const mid = (lo + hi) / 2;
			if (cluster(10 ** mid).ari > 0.5) hi = mid;
			else lo = mid;
		}
		return 10 ** ((lo + hi) / 2);
	})();

	let logS = $state(0);
	const s = $derived(10 ** logS);
	const now = $derived(cluster(s));
	const setS = (v: number) => (logS = Math.log10(v));

	/** The border between the two centres (equal distance in the scaled space), in original units. */
	function border(c: number[][], x: (v: number) => number, y: (v: number) => number) {
		const [a1, b1] = c[0];
		const [a2, b2] = c[1];
		// 2(a2 − a1)·size + 2(b2 − b1)·s·dist = |c2|² − |c1|²
		const A = 2 * (a2 - a1);
		const B = 2 * (b2 - b1) * s;
		const C = a2 * a2 + b2 * b2 - a1 * a1 - b1 * b1;
		const pts: [number, number][] = [];
		const [x0, x1] = SIZE_DOMAIN;
		const [y0, y1] = DIST_DOMAIN;
		if (Math.abs(B) > 1e-12)
			for (const xs of [x0, x1]) {
				const yv = (C - A * xs) / B;
				if (yv >= y0 && yv <= y1) pts.push([xs, yv]);
			}
		if (Math.abs(A) > 1e-12)
			for (const yv of [y0, y1]) {
				const xs = (C - B * yv) / A;
				if (xs > x0 && xs < x1) pts.push([xs, yv]);
			}
		if (pts.length < 2) return '';
		return `M${x(pts[0][0])},${y(pts[0][1])}L${x(pts[1][0])},${y(pts[1][1])}`;
	}

	const fmtS = (v: number) =>
		v >= 100
			? Math.round(v).toLocaleString(lang)
			: v.toLocaleString(lang, { maximumSignificantDigits: 3 });
	const fmtNum = (v: number) => v.toLocaleString(lang);
	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 400)));
</script>

<div class="panel sim">
	<div class="controls">
		<Slider
			label={L.s}
			bind:value={logS}
			min={LOG_MIN}
			max={LOG_MAX}
			step={0.01}
			format={(v) => fmtS(10 ** v)}
		/>
		<div class="buttons">
			<Button onclick={() => setS(1)}>{L.presetKm}</Button>
			<Button onclick={() => setS(1000)}>{L.presetM}</Button>
			<Button onclick={() => setS(sStd)}>{L.presetStd}</Button>
			<Button onclick={() => setS(sMm)}>{L.presetMm}</Button>
			<Button onclick={() => setS(1)}>{t(lang, 'controls.reset')}</Button>
		</div>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(SIZE_DOMAIN).range([0, innerWidth])}
					{@const y = scaleLinear().domain(DIST_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={L.distAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.sizeAxis} format={fmtNum} />
					<path class="border" d={border(now.centres, x, y)} />
					{#each X as [a, b], i (i)}
						<circle
							class="pt"
							cx={x(a)}
							cy={y(b)}
							r="5"
							style="--c: {clusterColor(now.labels[i])}"
						/>
					{/each}
					{#each now.centres as [a, b], c (c)}
						<rect
							class="centre"
							x={x(a) - 7}
							y={y(b / s) - 7}
							width="14"
							height="14"
							style="--c: {clusterColor(c)}"
						/>
					{/each}
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: L.legA, color: clusterColor(0), kind: 'dot' },
					{ label: L.legB, color: clusterColor(1), kind: 'dot' },
					{ label: L.legCentre, color: 'var(--ink)', kind: 'swatch' },
					{ label: L.legBorder, color: 'var(--ink-2)', dashed: true }
				]}
			/>
		</div>

		<div class="readout">
			<p class="note strong" role="status">{now.ari > 0.5 ? L.byPlace : L.bySize}</p>
			<p class="note">{fill(L.ari, { a: fmt(lang, now.ari, 2) })}</p>
			<p class="label">{L.curveTitle}</p>
			<Chart label={L.curve} height={190} margin={{ top: 12, right: 12, bottom: 40, left: 40 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const sx = scaleLog()
						.domain([10 ** LOG_MIN, 10 ** LOG_MAX])
						.range([0, innerWidth])}
					{@const sy = scaleLinear().domain([-0.1, 1.05]).range([innerHeight, 0])}
					<AxisY
						scale={sy}
						{innerWidth}
						tickValues={[0, 0.5, 1]}
						grid
						format={(v) => fmt(lang, v, 1)}
					/>
					<AxisX
						scale={sx}
						{innerHeight}
						tickValues={[0.1, 1, 10, 100, 1000]}
						label={L.sAxis}
						format={(v) => v.toLocaleString(lang)}
					/>
					<Line points={curve} xScale={sx} yScale={sy} color="var(--series-1)" />
					<line class="mk mm" x1={sx(sMm)} x2={sx(sMm)} y1="0" y2={innerHeight} />
					<line class="mk std" x1={sx(sStd)} x2={sx(sStd)} y1="0" y2={innerHeight} />
					<line class="mk you" x1={sx(s)} x2={sx(s)} y1="0" y2={innerHeight} />
					<circle class="dot you" cx={sx(s)} cy={sy(now.ari)} r="5" />
				{/snippet}
			</Chart>
			<Legend
				items={[
					{ label: `${L.markYours} (${fmtS(s)})`, color: 'var(--series-3)', kind: 'dot' },
					{ label: `${L.markStd} (${fmtS(sStd)})`, color: 'var(--series-2)' },
					{ label: `${L.markMm} (${fmtS(sMm)})`, color: 'var(--ink-2)' }
				]}
			/>
			<p class="note">{fill(L.flip, { s: fmtS(flipS), std: fmtS(sStd), mm: fmtS(sMm) })}</p>
		</div>
	</div>
</div>

<PythonPanel
	code={kmeansScalingPython({ flats, s: Number(s.toPrecision(3)) })}
	label={L.pythonLabel}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.4fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.pt {
		fill: var(--c);
		stroke: var(--surface);
		stroke-width: 1.2;
	}
	.centre {
		fill: var(--c);
		stroke: var(--ink);
		stroke-width: 2;
	}
	.border {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.5;
		stroke-dasharray: 6 4;
	}
	.mk {
		stroke-width: 1.5;
		stroke-dasharray: 4 3;
	}
	.mk.you {
		stroke: var(--series-3);
		stroke-dasharray: none;
		stroke-width: 2;
	}
	.mk.std {
		stroke: var(--series-2);
	}
	.mk.mm {
		stroke: var(--ink-2);
	}
	.dot.you {
		fill: var(--series-3);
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
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
		margin: 0.25rem 0 0;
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
