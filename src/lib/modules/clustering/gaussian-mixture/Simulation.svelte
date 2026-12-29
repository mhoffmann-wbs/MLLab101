<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		covEllipse,
		ellipseCov,
		emPath,
		fitGmm,
		meanLogLikelihood,
		responsibilities,
		type Mixture
	} from '#lib/ml/gmm.ts';
	import { fishCatch, FISH_BOUNDS } from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python, type Component } from './python.ts';
	import Survey from './Survey.svelte';

	const K = 3;
	const MIN_AXIS = 0.5;
	const MAX_ITER = 60;
	/** Bars of the scoreboard need a positive scale; log-likelihoods are shifted by this floor. */
	const FLOOR = 20;
	const COLORS = ['var(--series-1)', 'var(--series-4)', 'var(--series-7)'];
	const START: Component[] = [
		{ mx: 19, my: 30, rx: 2.5, ry: 2.5, angle: 0 },
		{ mx: 33, my: 9, rx: 2.5, ry: 2.5, angle: 0 },
		{ mx: 41, my: 30, rx: 2.5, ry: 2.5, angle: 0 }
	];

	const text = {
		en: {
			exLake: 'Fish in a lake',
			exSurvey: 'How many species?',
			scenarioLake:
				'80 fish of three species from a lake. You set the three clouds by hand, then EM refines them.',
			scenarioSurvey:
				'A river survey: 125 fish, length and weight. How many clouds, and which shape? BIC weighs fit against the number of parameters.',
			hint: 'Drag the three handles of each ellipse: the centre moves it, the end of the long axis stretches and turns it, the end of the short axis sets its width.',
			xAxis: 'Length (cm)',
			yAxis: 'Weight (dag)',
			chart:
				'Scatter plot of fish length against weight with three ellipses, one per component, and the fish coloured by the component most responsible for them.',
			centre: 'Centre of cloud {n}: length {x} cm, weight {y} dag',
			long: 'Long axis of cloud {n}: half length {r}',
			short: 'Short axis of cloud {n}: half width {r}',
			legData: 'fish (faint = unsure)',
			legYours: 'your clouds',
			legModel: 'clouds after this step',
			metric: 'Mean log-likelihood per fish',
			gap: 'Gap to the fit',
			run: 'Run EM from your ellipses',
			restart: 'Start again from your ellipses',
			steps: 'EM iteration',
			stepOf: 'Iteration {i}',
			start: 'Start: your ellipses',
			e: 'E-step: every fish gets a probability for each cloud.',
			m: 'M-step: each cloud is refitted from its share of the fish.',
			llChart: 'Line chart of the mean log-likelihood after each EM iteration.',
			llNote: 'Mean log-likelihood per iteration (it never goes down)',
			iter: 'iteration',
			inspect: 'Inspect fish number',
			fishInfo: 'Fish {n}: length {x} cm, weight {y} dag',
			cloud: 'cloud {n}',
			probs: 'Probability for each cloud',
			uncertain: 'Almost 50/50: this fish could belong to two clouds.'
		},
		de: {
			exLake: 'Fische im See',
			exSurvey: 'Wie viele Arten?',
			scenarioLake:
				'80 Fische dreier Arten aus einem See. Du legst die drei Wolken von Hand fest, dann verbessert EM sie.',
			scenarioSurvey:
				'Eine Zählung im Fluss: 125 Fische, Länge und Gewicht. Wie viele Wolken und welche Form? BIC wägt die Anpassung gegen die Zahl der Parameter ab.',
			hint: 'Zieh die drei Griffe jeder Ellipse: Der Mittelpunkt verschiebt sie, das Ende der langen Achse streckt und dreht sie, das Ende der kurzen Achse legt ihre Breite fest.',
			xAxis: 'Länge (cm)',
			yAxis: 'Gewicht (dag)',
			chart:
				'Streudiagramm von Fischlänge gegen Gewicht mit drei Ellipsen, eine pro Komponente, und den Fischen in der Farbe der Komponente, die am meisten für sie verantwortlich ist.',
			centre: 'Mittelpunkt von Wolke {n}: Länge {x} cm, Gewicht {y} dag',
			long: 'Lange Achse von Wolke {n}: Halblänge {r}',
			short: 'Kurze Achse von Wolke {n}: Halbbreite {r}',
			legData: 'Fische (blass = unsicher)',
			legYours: 'deine Wolken',
			legModel: 'Wolken nach diesem Schritt',
			metric: 'Mittlere Log-Likelihood pro Fisch',
			gap: 'Abstand zur Anpassung',
			run: 'EM von deinen Ellipsen aus starten',
			restart: 'Neu von deinen Ellipsen starten',
			steps: 'EM-Iteration',
			stepOf: 'Iteration {i}',
			start: 'Start: deine Ellipsen',
			e: 'E-Schritt: Jeder Fisch bekommt für jede Wolke eine Wahrscheinlichkeit.',
			m: 'M-Schritt: Jede Wolke wird aus ihrem Anteil der Fische neu angepasst.',
			llChart: 'Liniendiagramm der mittleren Log-Likelihood nach jeder EM-Iteration.',
			llNote: 'Mittlere Log-Likelihood pro Iteration (sie sinkt nie)',
			iter: 'Iteration',
			inspect: 'Fisch Nummer ansehen',
			fishInfo: 'Fisch {n}: Länge {x} cm, Gewicht {y} dag',
			cloud: 'Wolke {n}',
			probs: 'Wahrscheinlichkeit für jede Wolke',
			uncertain: 'Fast 50/50: Dieser Fisch könnte zu zwei Wolken gehören.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const X = fishCatch.map((p) => [p.x, p.y]);
	const [XD, YD] = FISH_BOUNDS;
	const best = fitGmm(X, K, 0);
	const bestLl = meanLogLikelihood(X, best);

	type Example = 'lake' | 'survey';
	let example = $state<Example>('lake');
	let surveyCode = $state('');
	const exampleOptions = $derived([
		{ value: 'lake' as const, label: L.exLake },
		{ value: 'survey' as const, label: L.exSurvey }
	]);
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}

	let mode = $state<'manual' | 'model'>('manual');
	let comps = $state<Component[]>(START.map((c) => ({ ...c })));
	let path = $state.raw<Mixture[]>([]);
	let inspected = $state(1);
	const stepper = new Stepper({ interval: 450 });

	const toMixture = (cs: Component[]): Mixture =>
		cs.map((c) => ({
			weight: 1 / cs.length,
			mean: [c.mx, c.my],
			cov: ellipseCov(c.rx, c.ry, c.angle)
		}));
	const yours = $derived(toMixture(comps));
	const yourLl = $derived(meanLogLikelihood(X, yours));
	const current = $derived<Mixture | null>(path.length ? path[stepper.index] : null);
	const shown = $derived(mode === 'model' && current ? current : yours);
	const shownEllipses = $derived(
		shown.map((g) => ({ mean: g.mean, ...covEllipse(g.cov), weight: g.weight }))
	);
	const resp = $derived(responsibilities(X, shown));
	const shownLl = $derived(meanLogLikelihood(X, shown));
	const lls = $derived(path.map((m) => meanLogLikelihood(X, m)));
	const fish = $derived(Math.min(Math.max(inspected, 1), X.length) - 1);
	const fishProbs = $derived(resp[fish]);
	const fishUncertain = $derived(Math.max(...fishProbs) < 0.6);

	const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
	const dirs = (c: Component) => ({
		long: [Math.cos(c.angle), Math.sin(c.angle)],
		short: [-Math.sin(c.angle), Math.cos(c.angle)]
	});

	function handlesOf(c: Component): Point[] {
		const d = dirs(c);
		return [
			{ x: c.mx, y: c.my },
			{ x: c.mx + c.rx * d.long[0], y: c.my + c.rx * d.long[1] },
			{ x: c.mx + c.ry * d.short[0], y: c.my + c.ry * d.short[1] }
		];
	}
	function setHandles(i: number, next: Point[]) {
		const c = comps[i];
		const old = handlesOf(c);
		const moved = next.findIndex((p, j) => p.x !== old[j].x || p.y !== old[j].y);
		if (moved < 0) return;
		let n = { ...c };
		if (moved === 0) {
			n = { ...c, mx: next[0].x, my: next[0].y };
		} else if (moved === 1) {
			const vx = next[1].x - c.mx;
			const vy = next[1].y - c.my;
			const r = Math.hypot(vx, vy);
			if (r < MIN_AXIS) return;
			n = { ...c, rx: r, angle: Math.atan2(vy, vx), ry: Math.min(c.ry, r) };
		} else {
			const d = dirs(c);
			const dot = (next[2].x - c.mx) * d.short[0] + (next[2].y - c.my) * d.short[1];
			n = { ...c, ry: clamp(Math.abs(dot), MIN_AXIS, c.rx) };
		}
		comps = comps.map((old2, j) => (j === i ? n : old2));
	}

	$effect(() => () => stepper.pause());
	$effect(() => {
		if (mode === 'manual') stepper.pause();
	});

	function runFit() {
		path = emPath(X, yours, { maxIter: MAX_ITER });
		stepper.load(path.length);
	}
	function reset() {
		stepper.pause();
		comps = START.map((c) => ({ ...c }));
		path = [];
		stepper.load(0, { play: false });
	}

	/** Closed outline of the k-sigma ellipse, sampled in data space and mapped through the scales. */
	function outline(
		e: { mean: number[]; rx: number; ry: number; angle: number },
		k: number,
		x: (v: number) => number,
		y: (v: number) => number
	): string {
		const n = 72;
		const c = Math.cos(e.angle);
		const s = Math.sin(e.angle);
		let d = '';
		for (let i = 0; i < n; i++) {
			const t0 = (i / n) * 2 * Math.PI;
			const u = k * e.rx * Math.cos(t0);
			const v = k * e.ry * Math.sin(t0);
			const px = x(e.mean[0] + u * c - v * s);
			const py = y(e.mean[1] + u * s + v * c);
			d += `${i ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`;
		}
		return d + 'Z';
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 300), 440)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)', kind: 'dot' as const },
		{
			label: mode === 'model' && current ? L.legModel : L.legYours,
			color: mode === 'model' && current ? 'var(--series-2)' : 'var(--series-3)'
		}
	]);
	const onTrack = $derived(mode === 'model' && current !== null);
	const shift = (v: number) => Math.max(0, v + FLOOR);
	const fmtLl = (v: number) => fmt(lang, v - FLOOR, 2);
	const scoreYours = $derived(shift(onTrack ? shownLl : yourLl));
	const gap = $derived(bestLl - (onTrack ? shownLl : yourLl));
	const step = $derived(stepper.index);
	const fmtNum = (v: number) => v.toLocaleString(lang);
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
		<p class="note scenario">{example === 'survey' ? L.scenarioSurvey : L.scenarioLake}</p>
	</div>
	{#if example === 'survey'}
		<Survey bind:code={surveyCode} />
	{:else}
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>

		{#if mode === 'model'}
			<div class="buttons">
				<Button variant="primary" onclick={runFit}>
					{path.length ? L.restart : L.run}
				</Button>
			</div>
			<PlayControls {stepper} />
		{/if}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={L.chart} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const x = scaleLinear().domain(XD).range([0, innerWidth])}
						{@const y = scaleLinear().domain(YD).range([innerHeight, 0])}
						<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
						<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtNum} />
						<svg width={innerWidth} height={innerHeight} overflow="hidden">
							{#each shownEllipses as e, i (i)}
								<path
									class="ell"
									d={outline(e, 2, x, y)}
									fill="none"
									stroke={COLORS[i]}
									stroke-opacity="0.45"
									stroke-dasharray="4 3"
								/>
								<path
									class="ell"
									d={outline(e, 1, x, y)}
									fill={COLORS[i]}
									fill-opacity="0.14"
									stroke={COLORS[i]}
									stroke-width="2.5"
								/>
							{/each}
						</svg>
						{#each X as p, i (i)}
							{@const r = resp[i]}
							{@const top = Math.max(...r)}
							{@const comp = r.indexOf(top)}
							<!-- svelte-ignore a11y_no_static_element_interactions -->
							<circle
								class="pt"
								class:sel={i === fish}
								cx={x(p[0])}
								cy={y(p[1])}
								r={i === fish ? 6 : 4.5}
								fill={COLORS[comp]}
								fill-opacity={0.2 + 0.8 * ((top - 1 / K) / (1 - 1 / K))}
								onpointerenter={() => (inspected = i + 1)}
							/>
						{/each}
						{#if mode === 'manual'}
							{#each COLORS as color, i (i)}
								<DraggablePoints
									bind:points={() => handlesOf(comps[i]), (p) => setHandles(i, p)}
									xScale={x}
									yScale={y}
									{innerWidth}
									{innerHeight}
									stepX={0.1}
									stepY={0.1}
									radius={8}
									{color}
									describe={(p) => {
										const h = handlesOf(comps[i]);
										const n = i + 1;
										if (p.x === h[0].x && p.y === h[0].y)
											return fill(L.centre, { n, x: fmt(lang, p.x, 1), y: fmt(lang, p.y, 1) });
										if (p.x === h[1].x && p.y === h[1].y)
											return fill(L.long, { n, r: fmt(lang, comps[i].rx, 1) });
										return fill(L.short, { n, r: fmt(lang, comps[i].ry, 1) });
									}}
								/>
							{/each}
						{/if}
					{/snippet}
				</Chart>
				{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
				<Legend items={legendItems} />
			</div>

			<div class="readout">
				<Scoreboard
					metric={L.metric}
					yoursLabel={onTrack ? t(lang, 'fit.current') : undefined}
					yoursColor={onTrack ? 'var(--series-2)' : undefined}
					yours={scoreYours}
					best={shift(bestLl)}
					higherIsBetter
					matchedText={onTrack ? '' : undefined}
					showGap={false}
					format={fmtLl}
				/>
				<p class="note tabular">{L.gap}: {fmt(lang, Math.max(0, gap), 2)}</p>

				{#if mode === 'model' && current}
					<p class="eq tabular">{fill(L.stepOf, { i: step })}</p>
					<p class="note">{step === 0 ? L.start : `${L.e} ${L.m}`}</p>
				{/if}

				<div class="inspect">
					<Slider
						label={L.inspect}
						bind:value={inspected}
						min={1}
						max={X.length}
						step={1}
						format={(v) => String(v)}
					/>
					<p class="note tabular">
						{fill(L.fishInfo, {
							n: fish + 1,
							x: fmt(lang, X[fish][0], 1),
							y: fmt(lang, X[fish][1], 1)
						})}
					</p>
					<ul class="probs tabular" aria-label={L.probs}>
						{#each fishProbs as pr, i (i)}
							<li>
								<span class="sw" style:background={COLORS[i]}></span>
								<span>{fill(L.cloud, { n: i + 1 })}</span>
								<strong>{fmt(lang, pr * 100, 0)} %</strong>
								<span class="bar"
									><span style:width="{pr * 100}%" style:background={COLORS[i]}></span></span
								>
							</li>
						{/each}
					</ul>
					{#if fishUncertain}<p class="note">{L.uncertain}</p>{/if}
				</div>

				{#if mode === 'model' && path.length}
					<Chart label={L.llChart} height={150} margin={{ top: 8, right: 8, bottom: 30, left: 52 }}>
						{#snippet children({ innerWidth, innerHeight })}
							{@const lo = Math.min(...lls)}
							{@const hi = Math.max(...lls)}
							{@const pad = Math.max((hi - lo) * 0.08, 0.01)}
							{@const sx = scaleLinear()
								.domain([0, Math.max(1, path.length - 1)])
								.range([0, innerWidth])}
							{@const sy = scaleLinear()
								.domain([lo - pad, hi + pad])
								.range([innerHeight, 0])}
							<AxisY scale={sy} {innerWidth} ticks={3} format={(v) => fmt(lang, v, 1)} />
							<AxisX scale={sx} {innerHeight} ticks={4} label={L.iter} />
							<Line
								points={lls.slice(0, step + 1).map((v, i) => ({ x: i, y: v }))}
								xScale={sx}
								yScale={sy}
								color="var(--series-2)"
							/>
						{/snippet}
					</Chart>
					<p class="note">{L.llNote}</p>
				{/if}
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={example === 'survey'
		? surveyCode
		: python({ x: fishCatch.map((p) => p.x), y: fishCatch.map((p) => p.y), components: comps })}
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
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.ell {
		pointer-events: none;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.pt.sel {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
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
	.inspect {
		display: grid;
		gap: 0.4rem;
	}
	.probs {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		gap: 0.3rem;
		font-size: 0.85rem;
	}
	.probs li {
		display: grid;
		grid-template-columns: auto 1fr auto;
		gap: 0 0.5rem;
		align-items: center;
	}
	.sw {
		width: 10px;
		height: 10px;
		border-radius: 50%;
	}
	.bar {
		grid-column: 1 / -1;
		height: 5px;
		border-radius: 3px;
		background: var(--grid);
		overflow: hidden;
	}
	.bar span {
		display: block;
		height: 100%;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
