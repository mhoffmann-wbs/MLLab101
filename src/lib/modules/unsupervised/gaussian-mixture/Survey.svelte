<!--
	Second example of the Gaussian-mixture module: a river survey of 125 fish of four species.
	Here EM fits every mixture, and the choice is yours: how many clouds (k) and which shape
	(covariance type). BIC scores each choice as fit plus a charge per parameter. In You mode you
	try combinations; in Algorithm mode all 24 are fitted one by one and the lowest BIC wins.
-->
<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		COV_TYPES,
		covEllipse,
		fitGmmBest,
		nParameters,
		responsibilities,
		type CovType,
		type Mixture
	} from '#lib/ml/gmm.ts';
	import { adjustedRandIndex } from '#lib/ml/kmeans.ts';
	import { riverSurvey, riverSpeciesOf, RIVER_BOUNDS } from '#lib/data/clusters.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonSurvey } from './python.ts';

	let { code = $bindable('') }: { code?: string } = $props();

	const text = {
		en: {
			k: 'Number of clouds k',
			shape: 'Shape (covariance type)',
			spherical: 'Round: one spread per cloud, the same in every direction.',
			diag: 'Axis-aligned: a spread along length and one along weight, no tilt.',
			tied: 'Shared: one tilted ellipse, the same for all clouds.',
			full: 'Free: every cloud has its own size, width and tilt.',
			hint: 'EM fits the mixture you choose (best of 10 starts). Your part: choose k and the shape so that BIC is as low as possible.',
			xAxis: 'Length (cm)',
			yAxis: 'Weight (dag)',
			chart:
				'Scatter plot of length against weight of 125 fish with the fitted clouds as ellipses; each fish has the colour of its most likely cloud.',
			params: '{p} parameters',
			fitTerm: 'Misfit: −2 × log-likelihood',
			penalty: 'Charge: {p} parameters × ln {n}',
			bic: 'BIC',
			metric: 'BIC (lower is better)',
			bestLabel: "Algorithm's choice",
			yoursLabel: 'Your choice',
			gap: 'Above the lowest BIC by {g}',
			matched: 'Lowest BIC of all 24 choices.',
			species:
				'Agreement with the four species noted in the survey (the model never sees them): {a}',
			bicChart: 'BIC of every choice tried, by number of clouds k, one line per shape.',
			tried: 'Tried so far',
			run: 'Fit all 24 choices',
			again: 'Run again',
			algStart: 'Press the button: EM fits every shape with k = 1 to 6 and records its BIC.',
			algStep: 'Fitting {s} with k = {k}: BIC {b}.',
			algDone:
				'Lowest BIC: {s} with k = {k} ({b}). The plot shows that choice; the lines show every BIC.'
		},
		de: {
			k: 'Anzahl der Wolken k',
			shape: 'Form (Kovarianztyp)',
			spherical: 'Rund: eine Streuung pro Wolke, in jede Richtung gleich.',
			diag: 'Achsenparallel: eine Streuung entlang der Länge und eine entlang des Gewichts, ohne Neigung.',
			tied: 'Gemeinsam: eine geneigte Ellipse, für alle Wolken dieselbe.',
			full: 'Frei: Jede Wolke hat ihre eigene Größe, Breite und Neigung.',
			hint: 'EM passt die Mischung an, die du wählst (die beste von 10 Starts). Dein Teil: Wähle k und die Form so, dass BIC möglichst klein wird.',
			xAxis: 'Länge (cm)',
			yAxis: 'Gewicht (dag)',
			chart:
				'Streudiagramm von Länge gegen Gewicht von 125 Fischen mit den angepassten Wolken als Ellipsen; jeder Fisch hat die Farbe seiner wahrscheinlichsten Wolke.',
			params: '{p} Parameter',
			fitTerm: 'Fehlanpassung: −2 × Log-Likelihood',
			penalty: 'Aufschlag: {p} Parameter × ln {n}',
			bic: 'BIC',
			metric: 'BIC (kleiner ist besser)',
			bestLabel: 'Wahl des Algorithmus',
			yoursLabel: 'Deine Wahl',
			gap: 'Über dem kleinsten BIC um {g}',
			matched: 'Kleinstes BIC aller 24 Möglichkeiten.',
			species: 'Übereinstimmung mit den vier Arten aus der Zählung (das Modell sieht sie nie): {a}',
			bicChart: 'BIC jeder ausprobierten Wahl nach Anzahl der Wolken k, eine Linie pro Form.',
			tried: 'Bisher ausprobiert',
			run: 'Alle 24 Möglichkeiten anpassen',
			again: 'Neu abspielen',
			algStart: 'Drück den Knopf: EM passt jede Form mit k = 1 bis 6 an und notiert ihr BIC.',
			algStep: 'Passe {s} mit k = {k} an: BIC {b}.',
			algDone:
				'Kleinstes BIC: {s} mit k = {k} ({b}). Das Diagramm zeigt diese Wahl, die Linien jedes BIC.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const X = riverSurvey.map((p) => [p.x, p.y]);
	const n = X.length;
	const [XD, YD] = RIVER_BOUNDS;
	const KS = [1, 2, 3, 4, 5, 6];
	const PALETTE = [1, 2, 3, 4, 5, 6, 7, 8].map((i) => `var(--series-${i})`);
	const TYPE_COLORS: Record<CovType, string> = {
		spherical: 'var(--series-4)',
		diag: 'var(--series-5)',
		tied: 'var(--series-7)',
		full: 'var(--series-2)'
	};
	/** Bars of the scoreboard start at this BIC, so that the differences show. */
	const FLOOR = 1300;
	/** All 24 choices in the order the algorithm tries them. */
	const CELLS = COV_TYPES.flatMap((covType) => KS.map((k) => ({ covType, k })));
	const key = (covType: CovType, k: number) => `${covType}${k}`;

	interface Fit {
		mixture: Mixture;
		logLikelihood: number;
		bic: number;
	}
	/** Fits by choice (deterministic, so a plain memo); filled on demand and in the background. */
	// eslint-disable-next-line svelte/prefer-svelte-reactivity -- a plain memo; `cached` signals changes
	const memo = new Map<string, Fit>();
	function fitOf(covType: CovType, k: number): Fit {
		const id = key(covType, k);
		let f = memo.get(id);
		if (!f) memo.set(id, (f = fitGmmBest(X, k, { covType, nInit: 10 })));
		return f;
	}
	/** How many choices are in the memo; changes trigger the winner's update. */
	let cached = $state(0);
	$effect(() => {
		let i = 0;
		let timer: ReturnType<typeof setTimeout>;
		const next = () => {
			if (i >= CELLS.length) return;
			fitOf(CELLS[i].covType, CELLS[i].k);
			i++;
			cached = memo.size;
			timer = setTimeout(next, 0);
		};
		timer = setTimeout(next, 50);
		return () => clearTimeout(timer);
	});

	let mode = $state<'manual' | 'model'>('manual');
	let k = $state(2);
	let covType = $state<CovType>('spherical');
	let tried = $state<string[]>([key('spherical', 2)]);
	const stepper = new Stepper({ interval: 450 });
	$effect(() => () => stepper.pause());
	$effect(() => {
		if (mode === 'manual') stepper.pause();
	});

	function choose(nextType: CovType, nextK: number) {
		covType = nextType;
		k = nextK;
		const id = key(nextType, nextK);
		if (!tried.includes(id)) tried = [...tried, id];
	}

	const yours = $derived(fitOf(covType, k));
	const withFit = (c: { covType: CovType; k: number }) => ({ ...c, fit: fitOf(c.covType, c.k) });
	const lowest = () => CELLS.map(withFit).reduce((a, b) => (b.fit.bic < a.fit.bic ? b : a));
	/** The lowest BIC of all 24 choices, once they are fitted. */
	const winner = $derived(cached >= CELLS.length ? lowest() : null);

	const started = $derived(stepper.length > 0);
	const step = $derived(started ? stepper.index : -1);
	/** In Algorithm mode, index 24 is the final pick. */
	const done = $derived(started && step >= CELLS.length);
	const algCell = $derived(
		mode === 'model' && started ? (done ? (winner ?? lowest()) : withFit(CELLS[step])) : null
	);
	const shownType = $derived(algCell ? algCell.covType : covType);
	const shownK = $derived(algCell ? algCell.k : k);
	const shown = $derived(algCell ? algCell.fit : yours);
	const params = $derived(nParameters(shownK, 2, shownType));
	const misfit = $derived(-2 * n * shown.logLikelihood);
	const penalty = $derived(params * Math.log(n));

	const ellipses = $derived(shown.mixture.map((g) => ({ mean: g.mean, ...covEllipse(g.cov) })));
	const resp = $derived(responsibilities(X, shown.mixture));
	const labels = $derived(resp.map((r) => r.indexOf(Math.max(...r))));
	const ari = $derived(adjustedRandIndex(riverSpeciesOf, labels));

	/** Points of the BIC chart: the choices you tried, or those the algorithm has fitted so far. */
	const chartCells = $derived(
		mode === 'model'
			? started
				? CELLS.slice(0, Math.min(step + 1, CELLS.length)).map(withFit)
				: []
			: CELLS.filter((c) => tried.includes(key(c.covType, c.k))).map(withFit)
	);
	const lines = $derived(
		COV_TYPES.map((ct) => ({
			covType: ct,
			points: chartCells
				.filter((c) => c.covType === ct)
				.sort((a, b) => a.k - b.k)
				.map((c) => ({ x: c.k, y: c.fit.bic }))
		}))
	);
	const marked = $derived(algCell ?? { covType, k, fit: yours });

	function run() {
		stepper.load(CELLS.length + 1);
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		k = 2;
		covType = 'spherical';
		tried = [key('spherical', 2)];
	}

	function outline(
		e: { mean: number[]; rx: number; ry: number; angle: number },
		s: number,
		x: (v: number) => number,
		y: (v: number) => number
	): string {
		const m = 72;
		const c = Math.cos(e.angle);
		const sn = Math.sin(e.angle);
		let d = '';
		for (let i = 0; i < m; i++) {
			const t0 = (i / m) * 2 * Math.PI;
			const u = s * e.rx * Math.cos(t0);
			const v = s * e.ry * Math.sin(t0);
			d += `${i ? 'L' : 'M'}${x(e.mean[0] + u * c - v * sn).toFixed(1)},${y(e.mean[1] + u * sn + v * c).toFixed(1)}`;
		}
		return d + 'Z';
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.75, 300), 440)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const kOptions = KS.map((v) => ({ value: v, label: String(v) }));
	const typeOptions = COV_TYPES.map((v) => ({ value: v, label: v }));
	const legendItems = $derived(
		COV_TYPES.map((ct) => ({ label: ct, color: TYPE_COLORS[ct], kind: 'line' as const }))
	);
	const num = (v: number) => fmt(lang, v, 1);
	const fmtNum = (v: number) => v.toLocaleString(lang);

	$effect(() => {
		code = pythonSurvey({
			x: riverSurvey.map((p) => p.x),
			y: riverSurvey.map((p) => p.y),
			k,
			covType
		});
	});
</script>

<div class="field">
	<span class="label">{t(lang, 'fit.mode')}</span>
	<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
</div>

{#if mode === 'manual'}
	<div class="controls">
		<div class="field">
			<span class="label">{L.k}</span>
			<SegmentedControl
				label={L.k}
				options={kOptions}
				bind:value={() => k, (v) => choose(covType, v)}
			/>
		</div>
		<div class="field">
			<span class="label">{L.shape}</span>
			<SegmentedControl
				label={L.shape}
				options={typeOptions}
				bind:value={() => covType, (v) => choose(v, k)}
			/>
		</div>
	</div>
	<p class="note">{L[covType]} {L.hint}</p>
{:else}
	<div class="buttons">
		<Button variant="primary" onclick={run}>{started ? L.again : L.run}</Button>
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
					{#each ellipses as e, i (i)}
						<path
							class="ell"
							d={outline(e, 2, x, y)}
							fill="none"
							stroke={PALETTE[i]}
							stroke-opacity="0.45"
							stroke-dasharray="4 3"
						/>
						<path
							class="ell"
							d={outline(e, 1, x, y)}
							fill={PALETTE[i]}
							fill-opacity="0.14"
							stroke={PALETTE[i]}
							stroke-width="2.5"
						/>
					{/each}
				</svg>
				{#each X as p, i (i)}
					{@const top = resp[i][labels[i]]}
					<circle
						class="pt"
						cx={x(p[0])}
						cy={y(p[1])}
						r="4"
						fill={PALETTE[labels[i]]}
						fill-opacity={shownK === 1 ? 1 : 0.2 + 0.8 * ((top - 1 / shownK) / (1 - 1 / shownK))}
					/>
				{/each}
			{/snippet}
		</Chart>
		<p class="note">{fill(L.species, { a: fmt(lang, ari, 2) })}</p>
	</div>

	<div class="readout">
		{#if mode === 'manual'}
			<Scoreboard
				metric={L.metric}
				yours={yours.bic - FLOOR}
				best={winner ? winner.fit.bic - FLOOR : null}
				yoursLabel={L.yoursLabel}
				bestLabel={L.bestLabel}
				matchedText={L.matched}
				showGap={false}
				format={(v) => num(v + FLOOR)}
			/>
			{#if winner && yours.bic - winner.fit.bic > 0.05}
				<p class="note tabular">{fill(L.gap, { g: num(yours.bic - winner.fit.bic) })}</p>
			{/if}
		{:else}
			<p class="note" role="status">
				{!started
					? L.algStart
					: done
						? fill(L.algDone, { s: shownType, k: shownK, b: num(shown.bic) })
						: fill(L.algStep, { s: shownType, k: shownK, b: num(shown.bic) })}
			</p>
		{/if}

		<dl class="terms tabular">
			<dt>{L.fitTerm}</dt>
			<dd>{num(misfit)}</dd>
			<dt>{fill(L.penalty, { p: params, n })}</dt>
			<dd>+ {num(penalty)}</dd>
			<dt><strong>{L.bic}</strong> ({shownType}, k = {shownK})</dt>
			<dd><strong>= {num(shown.bic)}</strong></dd>
		</dl>

		<Chart label={L.bicChart} height={190} margin={{ top: 10, right: 10, bottom: 32, left: 52 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const sx = scaleLinear().domain([0.7, 6.3]).range([0, innerWidth])}
				{@const sy = scaleLinear().domain([1320, 1920]).range([innerHeight, 0])}
				<AxisY scale={sy} {innerWidth} ticks={4} grid format={fmtNum} />
				<AxisX scale={sx} {innerHeight} ticks={6} label="k" format={(v) => String(v)} />
				{#each lines as l (l.covType)}
					{#if l.points.length > 1}
						<Line points={l.points} xScale={sx} yScale={sy} color={TYPE_COLORS[l.covType]} />
					{/if}
					{#each l.points as p (p.x)}
						<circle cx={sx(p.x)} cy={sy(p.y)} r="3.5" fill={TYPE_COLORS[l.covType]} />
					{/each}
				{/each}
				{#if chartCells.length}
					<circle
						class="mark"
						cx={sx(marked.k)}
						cy={sy(marked.fit.bic)}
						r="7"
						fill="none"
						stroke="var(--ink)"
						stroke-width="2"
					/>
				{/if}
			{/snippet}
		</Chart>
		<Legend items={legendItems} />
	</div>
</div>

<style>
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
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
	.ell {
		pointer-events: none;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
		min-width: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.terms {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.2rem 0.75rem;
		margin: 0;
		font-size: 0.85rem;
	}
	.terms dt {
		color: var(--ink-2);
	}
	.terms dd {
		margin: 0;
		text-align: right;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
