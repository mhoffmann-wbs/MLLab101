<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		fitLinear,
		gradientDescentLinear,
		mseLinear,
		predictRow,
		r2Linear,
		type LinearModel
	} from '#lib/ml/linear.ts';
	import { fitOls } from '#lib/ml/linreg.ts';
	import {
		apartmentsWithDistance,
		DISTANCE_DOMAIN,
		RENT_DOMAIN,
		SIZE_DOMAIN
	} from '#lib/data/apartments.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const STEPS = 40;
	/** Distances (km) for which the model is drawn as a line of rent against size. */
	const SLICES = [2, 8, 14];

	const text = {
		en: {
			intercept: 'Intercept (€)',
			sizeW: 'Size weight (€ per m²)',
			distW: 'Distance weight (€ per km)',
			xAxis: 'Living area (m²)',
			yAxis: 'Rent per month (€)',
			predAxis: 'Predicted rent (€)',
			actualAxis: 'Actual rent (€)',
			chart:
				'Scatter plot of apartment size against rent. Stronger-coloured dots are further from the centre. Three parallel lines show the model for 2, 8 and 14 km from the centre.',
			predChart:
				'Scatter plot of actual rent against the rent your model predicts, with the diagonal for perfect predictions.',
			legData: 'apartments (stronger colour = further out)',
			legYours: 'your model',
			legModel: 'algorithm',
			km: '{d} km',
			sideNote: 'The three lines are one plane seen from the side, cut at three distances.',
			predTitle: 'Predicted vs. actual',
			predNote: 'On the diagonal the prediction is perfect.',
			lr: 'Learning rate',
			loss: 'MSE per step',
			lossChart: 'Line chart of the mean squared error after each gradient-descent step.',
			stepAxis: 'step',
			equation: 'rent ≈ {b} + {s} · size {d} · distance',
			r2: 'R² = {r}: the share of the rents’ variation the model explains.',
			sizeOnly: 'Size alone gives rent ≈ {b} + {s} · size, a slope of {s} € per m².',
			restart: 'Start again from your model'
		},
		de: {
			intercept: 'Achsenabschnitt (€)',
			sizeW: 'Gewicht Größe (€ pro m²)',
			distW: 'Gewicht Entfernung (€ pro km)',
			xAxis: 'Wohnfläche (m²)',
			yAxis: 'Miete pro Monat (€)',
			predAxis: 'Vorhergesagte Miete (€)',
			actualAxis: 'Tatsächliche Miete (€)',
			chart:
				'Streudiagramm von Wohnfläche gegen Miete. Kräftiger gefärbte Punkte liegen weiter vom Zentrum entfernt. Drei parallele Geraden zeigen das Modell für 2, 8 und 14 km Entfernung.',
			predChart:
				'Streudiagramm der tatsächlichen Miete gegen die von deinem Modell vorhergesagte Miete, mit der Diagonale für perfekte Vorhersagen.',
			legData: 'Wohnungen (kräftigere Farbe = weiter draußen)',
			legYours: 'dein Modell',
			legModel: 'Algorithmus',
			km: '{d} km',
			sideNote:
				'Die drei Geraden sind eine Ebene von der Seite gesehen, geschnitten bei drei Entfernungen.',
			predTitle: 'Vorhersage gegen Wirklichkeit',
			predNote: 'Auf der Diagonale ist die Vorhersage perfekt.',
			lr: 'Lernrate',
			loss: 'MSE pro Schritt',
			lossChart:
				'Liniendiagramm des mittleren quadratischen Fehlers nach jedem Schritt des Gradientenabstiegs.',
			stepAxis: 'Schritt',
			equation: 'Miete ≈ {b} + {s} · Fläche {d} · Entfernung',
			r2: 'R² = {r}: der Anteil der Streuung der Mieten, den das Modell erklärt.',
			sizeOnly: 'Die Größe allein ergibt Miete ≈ {b} + {s} · Fläche, also {s} € pro m².',
			restart: 'Neu von deinem Modell starten'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const data = apartmentsWithDistance();
	const X = data.map((d) => [d.size, d.distance]);
	const ys = data.map((d) => d.rent);
	const sizes = data.map((d) => d.size);
	const distances = data.map((d) => d.distance);
	const best = fitLinear(X, ys);
	const bestMse = mseLinear(best, X, ys);
	const sizeOnly = fitOls(sizes, ys);

	// Start from the size-only line the reader already knows, with distance switched off.
	const START = {
		intercept: Math.round(sizeOnly.intercept / 5) * 5,
		size: Number(sizeOnly.slope.toFixed(1)),
		dist: 0
	};

	let mode = $state<'manual' | 'model'>('manual');
	let intercept = $state(START.intercept);
	let sizeW = $state(START.size);
	let distW = $state(START.dist);
	let learningRate = $state(0.1);
	let path = $state<LinearModel[]>([]);
	const stepper = new Stepper({ interval: 70 });

	const yours = $derived<LinearModel>({ weights: [sizeW, distW], intercept });
	const modelLine = $derived(path.length ? path[stepper.index] : null);
	const algo = $derived(mode === 'model' && modelLine ? modelLine : null);
	const shown = $derived(algo ?? yours);
	const shownMse = $derived(mseLinear(shown, X, ys));
	const shownR2 = $derived(r2Linear(shown, X, ys));
	const losses = $derived(path.map((m) => mseLinear(m, X, ys)));

	$effect(() => () => stepper.pause());

	function runFit() {
		path = gradientDescentLinear(X, ys, yours, { learningRate, steps: STEPS });
		stepper.load(path.length);
	}

	function reset() {
		stepper.pause();
		intercept = START.intercept;
		sizeW = START.size;
		distW = START.dist;
		path = [];
		stepper.load(0, { play: false });
		learningRate = 0.1;
	}

	/** The model as a line of rent against size at a fixed distance, clipped to the plot. */
	function slice(m: LinearModel, d: number) {
		const [x0, x1] = SIZE_DOMAIN;
		const [ylo, yhi] = RENT_DOMAIN;
		const at = (x: number) => predictRow(m, [x, d]);
		const k = m.weights[0];
		const c = at(0);
		let a = x0;
		let b = x1;
		if (Math.abs(k) < 1e-12)
			return c >= ylo && c <= yhi
				? [
						{ x: a, y: c },
						{ x: b, y: c }
					]
				: [];
		const xa = (ylo - c) / k;
		const xb = (yhi - c) / k;
		a = Math.max(a, Math.min(xa, xb));
		b = Math.min(b, Math.max(xa, xb));
		return a < b
			? [
					{ x: a, y: at(a) },
					{ x: b, y: at(b) }
				]
			: [];
	}

	/** End-of-line label heights (px), pushed apart so labels never overlap. */
	function dodge(ys: (number | null)[], gap = 13): (number | null)[] {
		const idx = ys.map((v, i) => i).filter((i) => ys[i] !== null);
		idx.sort((a, b) => (ys[a] as number) - (ys[b] as number));
		const out = [...ys];
		let prev = -Infinity;
		for (const i of idx) {
			out[i] = Math.max(ys[i] as number, prev + gap);
			prev = out[i] as number;
		}
		return out;
	}

	/** Dots get darker the further out the apartment lies. */
	const shade = (d: number) => {
		const f = (d - DISTANCE_DOMAIN[0]) / (DISTANCE_DOMAIN[1] - DISTANCE_DOMAIN[0]);
		return `color-mix(in srgb, var(--series-1) ${Math.round(15 + 85 * Math.min(1, Math.max(0, f)))}%, var(--surface))`;
	};

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 400)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		...(algo ? [{ label: L.legModel, color: 'var(--series-2)' }] : [])
	]);
	const fmtNum = (v: number) => v.toLocaleString(lang);
	const fmtK = (v: number) => (v >= 1000 ? `${fmt(lang, v / 1000, 1)}k` : fmt(lang, v, 0));
	const fmtMse = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 0) : '∞');
	const signed = (v: number) => (v < 0 ? '−' : '+') + ' ' + fmt(lang, Math.abs(v), 2);
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.intercept}
				bind:value={intercept}
				min={-500}
				max={1500}
				step={5}
				format={(v) => fmt(lang, v, 0)}
			/>
			<Slider
				label={L.sizeW}
				bind:value={sizeW}
				min={0}
				max={25}
				step={0.1}
				format={(v) => fmt(lang, v, 1)}
			/>
			<Slider
				label={L.distW}
				bind:value={distW}
				min={-120}
				max={40}
				step={0.5}
				format={(v) => fmt(lang, v, 1)}
			/>
		</div>
	{:else}
		<div class="controls">
			<Slider
				label={L.lr}
				bind:value={learningRate}
				min={0.01}
				max={1.1}
				step={0.01}
				format={(v) => fmt(lang, v, 2)}
			/>
			<div class="buttons">
				<Button variant="primary" onclick={runFit}
					>{path.length ? L.restart : t(lang, 'fit.run')}</Button
				>
			</div>
		</div>
		<PlayControls {stepper} />
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={L.chart}
				height={chartHeight}
				margin={{ top: 16, right: 48, bottom: 44, left: 62 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(SIZE_DOMAIN).range([0, innerWidth])}
					{@const y = scaleLinear().domain(RENT_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtNum} />
					{@const yoursPts = SLICES.map((d) => slice(yours, d))}
					{@const algoPts = algo ? SLICES.map((d) => slice(algo, d)) : []}
					{@const yoursLab = dodge(yoursPts.map((p) => (p.length ? y(p[1].y) : null)))}
					{@const algoLab = dodge(algoPts.map((p) => (p.length ? y(p[1].y) : null)))}
					{#each SLICES as d, k (d)}
						{@const pts = yoursPts[k]}
						<Line
							points={pts}
							xScale={x}
							yScale={y}
							color="var(--series-3)"
							dashed={mode === 'model'}
							width={2}
						/>
						{#if pts.length && !algo}
							<text class="lab yours" x={x(pts[1].x) + 4} y={yoursLab[k]} dy="0.32em"
								>{fill(L.km, { d })}</text
							>
						{/if}
						{#if algo}
							{@const ap = algoPts[k]}
							<Line points={ap} xScale={x} yScale={y} color="var(--series-2)" width={2.5} />
							{#if ap.length}
								<text class="lab model" x={x(ap[1].x) + 4} y={algoLab[k]} dy="0.32em"
									>{fill(L.km, { d })}</text
								>
							{/if}
						{/if}
					{/each}
					{#each data as d, i (i)}
						<circle
							class="pt"
							cx={x(d.size)}
							cy={y(d.rent)}
							r="4.5"
							style:fill={shade(d.distance)}
						/>
					{/each}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
			<p class="note">{L.sideNote}</p>
		</div>

		<div class="readout">
			<Scoreboard
				metric="MSE"
				yoursLabel={algo ? t(lang, 'fit.current') : undefined}
				yoursColor={algo ? 'var(--series-2)' : undefined}
				yours={shownMse}
				best={bestMse}
				format={fmtMse}
			/>
			<p class="eq tabular">
				{fill(L.equation, {
					b: fmt(lang, shown.intercept, 0),
					s: fmt(lang, shown.weights[0], 2),
					d: signed(shown.weights[1])
				})}
			</p>
			<p class="note">{fill(L.r2, { r: fmt(lang, shownR2, 3) })}</p>
			<p class="note">
				{fill(L.sizeOnly, {
					b: fmt(lang, sizeOnly.intercept, 0),
					s: fmt(lang, sizeOnly.slope, 2)
				})}
			</p>

			<p class="subhead">{L.predTitle}</p>
			<Chart label={L.predChart} height={230} margin={{ top: 8, right: 12, bottom: 40, left: 68 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const px = scaleLinear().domain(RENT_DOMAIN).range([0, innerWidth])}
					{@const py = scaleLinear().domain(RENT_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={py} {innerWidth} label={L.predAxis} grid ticks={4} format={fmtK} />
					<AxisX scale={px} {innerHeight} label={L.actualAxis} ticks={4} format={fmtK} />
					<Line
						points={[
							{ x: RENT_DOMAIN[0], y: RENT_DOMAIN[0] },
							{ x: RENT_DOMAIN[1], y: RENT_DOMAIN[1] }
						]}
						xScale={px}
						yScale={py}
						color="var(--ink-2)"
						dashed
						width={1.5}
					/>
					{#each data as d, i (i)}
						{@const p = Math.min(RENT_DOMAIN[1], Math.max(RENT_DOMAIN[0], predictRow(shown, X[i])))}
						<circle
							class="pt"
							class:model={!!algo}
							cx={px(d.rent)}
							cy={py(p)}
							r="4"
							style:fill={shade(d.distance)}
						/>
					{/each}
				{/snippet}
			</Chart>
			<p class="note">{L.predNote}</p>

			{#if algo}
				<Chart label={L.lossChart} height={150} margin={{ top: 8, right: 8, bottom: 30, left: 64 }}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const finite = losses.filter(Number.isFinite)}
						{@const sx = scaleLinear()
							.domain([0, path.length - 1])
							.range([0, innerWidth])}
						{@const sy = scaleLinear()
							.domain([0, Math.min(Math.max(...finite, bestMse * 2), 1e7)])
							.range([innerHeight, 0])
							.clamp(true)}
						<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => fmtMse(v)} />
						<AxisX scale={sx} {innerHeight} ticks={4} label={L.stepAxis} />
						<Line
							points={losses
								.slice(0, stepper.index + 1)
								.map((v, i) => ({ x: i, y: Math.min(v, 1e7) }))}
							xScale={sx}
							yScale={sy}
							color="var(--series-2)"
						/>
					{/snippet}
				</Chart>
				<p class="note">{L.loss}</p>
			{/if}
		</div>
	</div>
</div>

<PythonPanel
	code={python({
		sizes,
		distances,
		rents: ys,
		intercept,
		sizeWeight: sizeW,
		distanceWeight: distW
	})}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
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
	.pt {
		stroke: var(--series-1);
		stroke-width: 1;
	}
	.pt.model {
		stroke: var(--series-2);
	}
	.lab {
		font-size: 0.72rem;
		font-weight: 600;
	}
	.lab.yours {
		fill: var(--ink-2);
	}
	.lab.model {
		fill: var(--series-2-ink);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.subhead {
		margin: 0.5rem 0 0;
		font-weight: 700;
		font-size: 0.95rem;
	}
	.eq {
		font-weight: 700;
		margin: 0.25rem 0 0;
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
