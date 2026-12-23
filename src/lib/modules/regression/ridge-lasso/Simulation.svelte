<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import {
		fitConstrained,
		fitLinear,
		l1,
		l2,
		mseLinear,
		standardize,
		type Penalty
	} from '#lib/ml/linear.ts';
	import { apartmentsWithDistance } from '#lib/data/apartments.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import LossSurface from '#lib/viz/LossSurface.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import FiveFeatures from './FiveFeatures.svelte';

	const START = { a: 60, b: -40 };
	const START_BUDGET = 150;
	const MAX_BUDGET = 450;
	/** Visible range of the size weight; the distance range follows from the chart's aspect ratio. */
	const X_DOMAIN = [-120, 420] as const;
	const Y_CENTRE = -60;
	const PATH_STEPS = 60;

	const text = {
		en: {
			penalty: 'Penalty',
			ridge: 'Ridge (circle)',
			lasso: 'Lasso (diamond)',
			budgetRidge: 'Budget for ‖w‖₂ (radius of the circle)',
			budgetLasso: 'Budget for ‖w‖₁ (reach of the diamond)',
			hint: 'Click the map, or move the green point with the arrow keys, to choose your weights.',
			xAxis: 'Weight of size (€ per std. dev.)',
			yAxis: 'Weight of distance (€ per std. dev.)',
			map: 'Contour map of the mean squared error over the weight of size and the weight of distance, with the budget region, your point and the algorithm’s best point inside the budget.',
			pointDesc: 'Your weights: size {a}, distance {b}',
			legYours: 'your weights',
			legModel: 'best inside the budget',
			legBudget: 'budget',
			legPath: 'best for every budget',
			legNone: 'no budget (least squares)',
			noBudget: 'no budget',
			projected: 'Your point was outside the budget, so it was pulled back to the edge.',
			weights: 'Weights (€ per std. dev.)',
			size: 'size',
			distance: 'distance',
			norm: 'Used: {n} of {t}',
			alpha: 'In scikit-learn: {m}(alpha={a}).',
			alphaNote:
				'Ridge and Lasso scale alpha differently, so the same budget gives different alphas.',
			dropped: 'The weight of {f} is exactly 0: the model dropped that feature.',
			unconstrained: 'The budget is large enough that nothing is shrunk: this is least squares.',
			coefChart:
				'Line chart of the two weights against the budget, with a vertical line at the current budget.',
			coefTitle: 'Weights for every budget',
			budgetAxis: 'budget',
			weightAxis: 'weight',
			sweep: 'Shrink the budget',
			sweeping: 'Shrink again',
			exTwo: 'Two features',
			exFive: 'Five features',
			scenarioTwo: '40 apartments: living area, distance to the centre and monthly rent.',
			scenarioFive:
				'40 other apartments with five features: living area, distance, rooms, floor and the house number. The house number has nothing to do with the rent.'
		},
		de: {
			penalty: 'Strafterm',
			ridge: 'Ridge (Kreis)',
			lasso: 'Lasso (Raute)',
			budgetRidge: 'Budget für ‖w‖₂ (Radius des Kreises)',
			budgetLasso: 'Budget für ‖w‖₁ (Reichweite der Raute)',
			hint: 'Klick auf die Karte oder bewege den grünen Punkt mit den Pfeiltasten, um deine Gewichte zu wählen.',
			xAxis: 'Gewicht der Fläche (€ pro Std.-abw.)',
			yAxis: 'Gewicht der Entfernung (€ pro Std.-abw.)',
			map: 'Höhenlinienkarte des mittleren quadratischen Fehlers über dem Gewicht der Fläche und dem Gewicht der Entfernung, mit Budgetbereich, deinem Punkt und dem besten Punkt des Algorithmus innerhalb des Budgets.',
			pointDesc: 'Deine Gewichte: Fläche {a}, Entfernung {b}',
			legYours: 'deine Gewichte',
			legModel: 'bestes im Budget',
			legBudget: 'Budget',
			legPath: 'bestes für jedes Budget',
			legNone: 'ohne Budget (kleinste Quadrate)',
			noBudget: 'ohne Budget',
			projected: 'Dein Punkt lag außerhalb des Budgets und wurde an den Rand zurückgezogen.',
			weights: 'Gewichte (€ pro Std.-abw.)',
			size: 'Fläche',
			distance: 'Entfernung',
			norm: 'Verbraucht: {n} von {t}',
			alpha: 'In scikit-learn: {m}(alpha={a}).',
			alphaNote:
				'Ridge und Lasso skalieren alpha unterschiedlich, dasselbe Budget ergibt also verschiedene alphas.',
			dropped: 'Das Gewicht der {f} ist genau 0: Das Modell hat dieses Merkmal herausgeworfen.',
			unconstrained:
				'Das Budget ist so groß, dass nichts verkleinert wird: Das ist die Kleinste-Quadrate-Lösung.',
			coefChart:
				'Liniendiagramm der beiden Gewichte gegen das Budget, mit einer senkrechten Linie beim aktuellen Budget.',
			coefTitle: 'Gewichte für jedes Budget',
			budgetAxis: 'Budget',
			weightAxis: 'Gewicht',
			sweep: 'Budget schrumpfen lassen',
			sweeping: 'Noch einmal schrumpfen',
			exTwo: 'Zwei Merkmale',
			exFive: 'Fünf Merkmale',
			scenarioTwo: '40 Wohnungen: Wohnfläche, Entfernung zum Zentrum und Monatsmiete.',
			scenarioFive:
				'40 andere Wohnungen mit fünf Merkmalen: Wohnfläche, Entfernung, Zimmer, Etage und Hausnummer. Die Hausnummer hat mit der Miete nichts zu tun.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const uid = $props.id();

	const rows = apartmentsWithDistance();
	const ys = rows.map((d) => d.rent);
	const { Z } = standardize(rows.map((d) => [d.size, d.distance]));
	const ybar = ys.reduce((s, v) => s + v, 0) / ys.length;
	const ols = fitLinear(Z, ys);
	const olsPoint = { a: ols.weights[0], b: ols.weights[1] };
	const loss = (a: number, b: number) => mseLinear({ weights: [a, b], intercept: ybar }, Z, ys);

	let example = $state<'two' | 'five'>('two');
	let fiveCode = $state('');
	const exampleOptions = $derived([
		{ value: 'two' as const, label: L.exTwo },
		{ value: 'five' as const, label: L.exFive }
	]);
	function setExample(next: 'two' | 'five') {
		if (next === example) return;
		example = next;
		reset();
		mode = 'manual';
	}

	let mode = $state<'manual' | 'model'>('manual');
	let penalty = $state<Penalty>('lasso');
	let budget = $state(START_BUDGET);
	let picked = $state({ ...START });
	let sweeping = $state(false);
	const stepper = new Stepper({ interval: 80 });

	const norm = $derived((w: number[]) => (penalty === 'ridge' ? l2(w) : l1(w)));
	const olsNorm = $derived(norm(ols.weights));
	const constrained = $derived(fitConstrained(Z, ys, penalty, budget));
	const bestW = $derived(constrained.model.weights);
	const bestMse = $derived(mseLinear(constrained.model, Z, ys));
	const bestPoint = $derived({ a: bestW[0], b: bestW[1] });

	// Your point: whatever you picked, scaled down onto the budget if it lies outside.
	const outside = $derived(norm([picked.a, picked.b]) > budget + 1e-9);
	const yours = $derived.by(() => {
		if (!outside) return picked;
		const k = budget / norm([picked.a, picked.b]);
		return { a: picked.a * k, b: picked.b * k };
	});
	const yourMse = $derived(loss(yours.a, yours.b));

	// The regularisation path: the best model for every budget from 0 up to the unconstrained solution.
	const pathBudgets = $derived(
		Array.from({ length: PATH_STEPS + 1 }, (_, i) => (olsNorm * i) / PATH_STEPS)
	);
	const regPath = $derived(
		mode === 'model'
			? pathBudgets.map((b) => ({ budget: b, w: fitConstrained(Z, ys, penalty, b).model.weights }))
			: []
	);
	const sweepBudgets = $derived([...pathBudgets].reverse());

	$effect(() => () => stepper.pause());
	$effect(() => {
		if (sweeping && stepper.length > 0) {
			budget = Number((sweepBudgets[stepper.index] ?? budget).toFixed(1));
		}
	});
	$effect(() => {
		void penalty;
		untrack(() => {
			sweeping = false;
			stepper.load(0, { play: false });
		});
	});

	function runSweep() {
		sweeping = true;
		stepper.load(sweepBudgets.length);
	}
	function reset() {
		sweeping = false;
		stepper.load(0, { play: false });
		penalty = 'lasso';
		budget = START_BUDGET;
		picked = { ...START };
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.85, 300), 460)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const penaltyOptions = $derived([
		{ value: 'ridge' as const, label: L.ridge },
		{ value: 'lasso' as const, label: L.lasso }
	]);
	const legendItems = $derived([
		{ label: L.legBudget, color: 'var(--ink-2)', kind: 'swatch' as const, opacity: 0.15 },
		{ label: L.legNone, color: 'var(--ink)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', kind: 'dot' as const },
		...(mode === 'model'
			? [
					{ label: L.legModel, color: 'var(--series-2)', kind: 'dot' as const },
					{ label: L.legPath, color: 'var(--series-2)' }
				]
			: [])
	]);
	const coefLegend = $derived([
		{ label: L.size, color: 'var(--series-1)' },
		{ label: L.distance, color: 'var(--series-4)' }
	]);

	const fmtNum = (v: number) => v.toLocaleString(lang);
	const fmtMse = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 0) : '∞');
	const shownW = $derived(mode === 'model' ? bestW : [yours.a, yours.b]);
	const shownNorm = $derived(norm(shownW));
	const dropped = $derived(
		mode === 'model' && budget > 0
			? [L.size, L.distance].filter((_, j) => Math.abs(bestW[j]) < 1e-6)
			: []
	);
	const alphaText = $derived(
		!Number.isFinite(constrained.alpha)
			? '∞'
			: constrained.alpha === 0
				? '0'
				: Number(constrained.alpha.toPrecision(3)).toString()
	);
	const modelName = $derived(penalty === 'ridge' ? 'Ridge' : 'Lasso');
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
		<p class="note scenario">{example === 'five' ? L.scenarioFive : L.scenarioTwo}</p>
	</div>
	{#if example === 'five'}
		<FiveFeatures bind:code={fiveCode} />
	{:else}
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>

		<div class="controls">
			<div class="field">
				<span class="label">{L.penalty}</span>
				<SegmentedControl label={L.penalty} options={penaltyOptions} bind:value={penalty} />
			</div>
			<Slider
				label={penalty === 'ridge' ? L.budgetRidge : L.budgetLasso}
				bind:value={budget}
				min={0}
				max={MAX_BUDGET}
				step={5}
				format={(v) => fmt(lang, v, 0)}
			/>
		</div>
		{#if mode === 'model'}
			<div class="buttons">
				<Button variant="primary" onclick={runSweep}>{sweeping ? L.sweeping : L.sweep}</Button>
			</div>
			<PlayControls {stepper} />
		{/if}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>

		<div class="main">
			<div class="plot" bind:clientWidth={boxWidth}>
				<Chart label={L.map} height={chartHeight}>
					{#snippet children({ innerWidth, innerHeight })}
						{@const span = (X_DOMAIN[1] - X_DOMAIN[0]) * (innerHeight / Math.max(1, innerWidth))}
						{@const x = scaleLinear().domain(X_DOMAIN).range([0, innerWidth])}
						{@const y = scaleLinear()
							.domain([Y_CENTRE - span / 2, Y_CENTRE + span / 2])
							.range([innerHeight, 0])}
						{@const cx = x(0)}
						{@const cy = y(0)}
						{@const rx = Math.abs(x(budget) - x(0))}
						{@const ry = Math.abs(y(budget) - y(0))}
						<AxisY scale={y} {innerWidth} label={L.yAxis} format={fmtNum} />
						<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtNum} />
						<LossSurface
							{loss}
							xScale={x}
							yScale={y}
							{innerWidth}
							{innerHeight}
							current={{ a: yours.a, b: yours.b }}
							onpick={mode === 'manual' ? (p) => (picked = p) : undefined}
							describe={(p) => fill(L.pointDesc, { a: fmt(lang, p.a, 0), b: fmt(lang, p.b, 0) })}
						/>
						<g class="overlay">
							<clipPath id="clip-{uid}">
								<rect width={innerWidth} height={innerHeight} />
							</clipPath>
							<g clip-path="url(#clip-{uid})">
								<line class="zero" x1="0" x2={innerWidth} y1={cy} y2={cy} />
								<line class="zero" x1={cx} x2={cx} y1="0" y2={innerHeight} />
								{#if penalty === 'ridge'}
									<ellipse class="region" {cx} {cy} {rx} {ry} />
								{:else}
									<path
										class="region"
										d="M{cx - rx},{cy}L{cx},{cy - ry}L{cx + rx},{cy}L{cx},{cy + ry}Z"
									/>
								{/if}
								{#if mode === 'model'}
									<Line
										points={regPath.map((p) => ({ x: p.w[0], y: p.w[1] }))}
										xScale={x}
										yScale={y}
										color="var(--series-2)"
										width={2}
									/>
								{/if}
							</g>
							<path class="cross" d="M{x(olsPoint.a) - 5},{y(olsPoint.b) - 5}l10,10m0,-10l-10,10" />
							<text class="note-svg" x={x(olsPoint.a) - 9} y={y(olsPoint.b) + 4} text-anchor="end"
								>{L.noBudget}</text
							>
							{#if mode === 'model'}
								<circle class="best" cx={x(bestPoint.a)} cy={y(bestPoint.b)} r="7" />
							{/if}
						</g>
					{/snippet}
				</Chart>
				{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
				<Legend items={legendItems} />
			</div>

			<div class="readout">
				<Scoreboard
					metric="MSE"
					yours={yourMse}
					best={mode === 'model' ? bestMse : null}
					format={fmtMse}
				/>
				<p class="eq tabular">
					{L.weights}: {L.size}
					{fmt(lang, shownW[0], 1)}, {L.distance}
					{fmt(lang, shownW[1], 1)}
				</p>
				<p class="note tabular">
					{fill(L.norm, { n: fmt(lang, shownNorm, 1), t: fmt(lang, budget, 0) })}
				</p>
				{#if mode === 'manual' && outside}
					<p class="note warn">{L.projected}</p>
				{/if}
				{#if mode === 'model'}
					{#if constrained.alpha === 0}
						<p class="note">{L.unconstrained}</p>
					{/if}
					{#each dropped as f (f)}
						<p class="note strong">{fill(L.dropped, { f })}</p>
					{/each}
					<p class="note tabular">{fill(L.alpha, { m: modelName, a: alphaText })}</p>
					<p class="note">{L.alphaNote}</p>
					<p class="note">{L.coefTitle}</p>
					<Chart
						label={L.coefChart}
						height={170}
						margin={{ top: 8, right: 12, bottom: 34, left: 48 }}
					>
						{#snippet children({ innerWidth, innerHeight })}
							{@const lo = Math.min(0, ...ols.weights) * 1.1}
							{@const hi = Math.max(0, ...ols.weights) * 1.1}
							{@const sx = scaleLinear().domain([0, MAX_BUDGET]).range([0, innerWidth])}
							{@const sy = scaleLinear().domain([lo, hi]).range([innerHeight, 0])}
							{@const pts = (j: number) => [
								...regPath.map((p) => ({ x: p.budget, y: p.w[j] })),
								{ x: MAX_BUDGET, y: ols.weights[j] }
							]}
							<AxisY scale={sy} {innerWidth} ticks={4} grid format={fmtNum} />
							<AxisX scale={sx} {innerHeight} ticks={5} label={L.budgetAxis} format={fmtNum} />
							<RuleY value={0} yScale={sy} {innerWidth} dashed={false} color="var(--axis)" />
							<Line points={pts(0)} xScale={sx} yScale={sy} color="var(--series-1)" />
							<Line points={pts(1)} xScale={sx} yScale={sy} color="var(--series-4)" />
							<RuleX value={budget} xScale={sx} {innerHeight} />
						{/snippet}
					</Chart>
					<Legend items={coefLegend} />
				{/if}
			</div>
		</div>
	{/if}
</div>

<PythonPanel
	code={example === 'five'
		? fiveCode
		: python({
				sizes: rows.map((d) => d.size),
				distances: rows.map((d) => d.distance),
				rents: ys,
				penalty,
				alpha: constrained.alpha,
				budget
			})}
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
	.overlay {
		pointer-events: none;
	}
	.region {
		fill: color-mix(in srgb, var(--ink) 12%, transparent);
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-linejoin: round;
	}
	.zero {
		stroke: var(--axis);
		stroke-width: 1;
	}
	.cross {
		fill: none;
		stroke: var(--ink);
		stroke-width: 2;
		stroke-linecap: round;
	}
	.note-svg {
		fill: var(--ink-2);
		font-size: 12px;
	}
	.best {
		fill: var(--series-2);
		stroke: var(--surface);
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
	.note.strong,
	.note.warn {
		color: var(--ink);
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
