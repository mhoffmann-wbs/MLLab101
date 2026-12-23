<script lang="ts">
	import { untrack } from 'svelte';
	import { scaleBand, scaleLinear } from 'd3';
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
	import { apartmentsWithExtras } from '#lib/data/apartments.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import { pythonFive } from './python.ts';

	const START_W = [150, 0, 0, 0, 0];
	const START_BUDGET = 250;
	const MAX_BUDGET = 550;
	const W_RANGE = 400;
	const PATH_STEPS = 60;
	const COLORS = [
		'var(--series-1)',
		'var(--series-4)',
		'var(--series-5)',
		'var(--series-7)',
		'var(--ink-2)'
	];
	/** The house number carries no information: drawn dashed and grey. */
	const DASHED = [false, false, false, false, true];

	const text = {
		en: {
			penalty: 'Penalty',
			ridge: 'Ridge (‖w‖₂)',
			lasso: 'Lasso (‖w‖₁)',
			budgetRidge: 'Budget for ‖w‖₂',
			budgetLasso: 'Budget for ‖w‖₁',
			features: ['size', 'distance', 'rooms', 'floor', 'house number'],
			weightOf: 'Weight of {f}',
			hint: 'Set one weight per feature (€ per std. dev.). If the five together exceed the budget, all are scaled down onto it.',
			barsTitle: 'The five weights',
			bars: 'Bar chart of the five weights in euros per standard deviation: yours, the algorithm’s best inside the budget, and a tick for the least-squares weight without a budget.',
			legYours: 'your weights',
			legModel: 'best inside the budget',
			legNone: 'no budget (least squares)',
			weightAxis: 'weight (€ per std. dev.)',
			projected: 'Your weights exceeded the budget, so all five were scaled down onto it.',
			norm: 'Used: {n} of {t}',
			alpha: 'In scikit-learn: {m}(alpha={a}).',
			zero: 'Exactly 0, dropped by the model: {list}.',
			none: 'No weight is exactly 0.',
			unconstrained: 'The budget is large enough that nothing is shrunk: this is least squares.',
			order: 'As the budget shrinks, lasso drops {list}. {last} stays longest.',
			orderRidge:
				'Ridge shrinks all five weights but drops none of them before the budget reaches 0.',
			pathTitle: 'Weights for every budget',
			pathChart:
				'Line chart of the five weights against the budget, with a vertical line at the current budget.',
			budgetAxis: 'budget',
			sweep: 'Shrink the budget',
			sweeping: 'Shrink again',
			and: 'and'
		},
		de: {
			penalty: 'Strafterm',
			ridge: 'Ridge (‖w‖₂)',
			lasso: 'Lasso (‖w‖₁)',
			budgetRidge: 'Budget für ‖w‖₂',
			budgetLasso: 'Budget für ‖w‖₁',
			features: ['Fläche', 'Entfernung', 'Zimmer', 'Etage', 'Hausnummer'],
			weightOf: 'Gewicht: {f}',
			hint: 'Stell für jedes Merkmal ein Gewicht ein (€ pro Std.-abw.). Überschreiten die fünf zusammen das Budget, werden alle auf das Budget verkleinert.',
			barsTitle: 'Die fünf Gewichte',
			bars: 'Balkendiagramm der fünf Gewichte in Euro pro Standardabweichung: deine, die besten des Algorithmus im Budget und ein Strich für das Kleinste-Quadrate-Gewicht ohne Budget.',
			legYours: 'deine Gewichte',
			legModel: 'beste im Budget',
			legNone: 'ohne Budget (kleinste Quadrate)',
			weightAxis: 'Gewicht (€ pro Std.-abw.)',
			projected:
				'Deine Gewichte lagen über dem Budget, deshalb wurden alle fünf auf das Budget verkleinert.',
			norm: 'Verbraucht: {n} von {t}',
			alpha: 'In scikit-learn: {m}(alpha={a}).',
			zero: 'Genau 0, vom Modell herausgeworfen: {list}.',
			none: 'Kein Gewicht ist genau 0.',
			unconstrained:
				'Das Budget ist so groß, dass nichts verkleinert wird: Das ist die Kleinste-Quadrate-Lösung.',
			order:
				'Wenn das Budget schrumpft, wirft Lasso nacheinander {list} heraus. {last} bleibt am längsten.',
			orderRidge:
				'Ridge verkleinert alle fünf Gewichte, wirft aber keines heraus, bevor das Budget 0 erreicht.',
			pathTitle: 'Gewichte für jedes Budget',
			pathChart:
				'Liniendiagramm der fünf Gewichte gegen das Budget, mit einer senkrechten Linie beim aktuellen Budget.',
			budgetAxis: 'Budget',
			sweep: 'Budget schrumpfen lassen',
			sweeping: 'Noch einmal schrumpfen',
			and: 'und'
		}
	};

	let { code = $bindable('') }: { code?: string } = $props();

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const list = (items: string[]) =>
		items.length < 2
			? (items[0] ?? '')
			: `${items.slice(0, -1).join(', ')} ${L.and} ${items[items.length - 1]}`;
	const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

	const rows = apartmentsWithExtras();
	const ys = rows.map((d) => d.rent);
	const { Z } = standardize(rows.map((d) => [d.size, d.distance, d.rooms, d.floor, d.house]));
	const ybar = ys.reduce((s, v) => s + v, 0) / ys.length;
	const ols = fitLinear(Z, ys);
	const P = ols.weights.length;

	let mode = $state<'manual' | 'model'>('manual');
	let penalty = $state<Penalty>('lasso');
	let budget = $state(START_BUDGET);
	let picked = $state([...START_W]);
	let sweeping = $state(false);
	const stepper = new Stepper({ interval: 80 });

	const norm = $derived((w: number[]) => (penalty === 'ridge' ? l2(w) : l1(w)));
	const olsNorm = $derived(norm(ols.weights));
	const constrained = $derived(fitConstrained(Z, ys, penalty, budget));
	const bestW = $derived(constrained.model.weights);
	const bestMse = $derived(mseLinear(constrained.model, Z, ys));

	// Your weights, scaled down onto the budget if they lie outside it.
	const outside = $derived(norm(picked) > budget + 1e-9);
	const yours = $derived(outside ? picked.map((w) => (w * budget) / norm(picked)) : picked);
	const yourMse = $derived(mseLinear({ weights: yours, intercept: ybar }, Z, ys));

	const pathBudgets = $derived(
		Array.from({ length: PATH_STEPS + 1 }, (_, i) => (olsNorm * i) / PATH_STEPS)
	);
	const regPath = $derived(
		mode === 'model'
			? pathBudgets.map((b) => ({ budget: b, w: fitConstrained(Z, ys, penalty, b).model.weights }))
			: []
	);
	const sweepBudgets = $derived([...pathBudgets].reverse());

	// The order in which the features leave the model as the budget shrinks (lasso only).
	const dropOrder = $derived.by(() => {
		const last = Array.from({ length: P }, (_, j) =>
			Math.max(0, ...regPath.filter((p) => Math.abs(p.w[j]) < 1e-6).map((p) => p.budget))
		);
		return Array.from({ length: P }, (_, j) => j).sort((i, j) => last[j] - last[i]);
	});

	$effect(() => {
		code = pythonFive({
			rows: rows.map((d) => [d.size, d.distance, d.rooms, d.floor, d.house, d.rent]),
			penalty,
			alpha: constrained.alpha,
			budget
		});
	});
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
		picked = [...START_W];
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const penaltyOptions = $derived([
		{ value: 'ridge' as const, label: L.ridge },
		{ value: 'lasso' as const, label: L.lasso }
	]);
	const barLegend = $derived([
		{ label: L.legYours, color: 'var(--series-3)', kind: 'swatch' as const },
		...(mode === 'model'
			? [{ label: L.legModel, color: 'var(--series-2)', kind: 'swatch' as const }]
			: []),
		{ label: L.legNone, color: 'var(--ink)' }
	]);
	const pathLegend = $derived(
		L.features.map((f, j) => ({ label: f, color: COLORS[j], dashed: DASHED[j] }))
	);

	const fmtNum = (v: number) => v.toLocaleString(lang);
	const fmtMse = (v: number) => (Number.isFinite(v) ? fmt(lang, v, 0) : '∞');
	const shownW = $derived(mode === 'model' ? bestW : yours);
	const zeros = $derived(
		budget > 0 ? L.features.filter((_, j) => Math.abs(shownW[j]) < 1e-6) : L.features
	);
	const alphaText = $derived(
		!Number.isFinite(constrained.alpha)
			? '∞'
			: constrained.alpha === 0
				? '0'
				: Number(constrained.alpha.toPrecision(3)).toString()
	);
	const modelName = $derived(penalty === 'ridge' ? 'Ridge' : 'Lasso');
	const orderText = $derived(
		penalty === 'ridge'
			? L.orderRidge
			: fill(L.order, {
					list: list(dropOrder.slice(0, -1).map((j) => L.features[j])),
					last: cap(L.features[dropOrder[P - 1]])
				})
	);
</script>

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
{#if mode === 'manual'}
	<div class="controls weights">
		{#each L.features as f, j (j)}
			<Slider
				label={fill(L.weightOf, { f })}
				bind:value={picked[j]}
				min={-W_RANGE}
				max={W_RANGE}
				step={5}
				format={(v) => fmt(lang, v, 0)}
			/>
		{/each}
	</div>
	<p class="hint">{L.hint}</p>
{:else}
	<div class="buttons">
		<Button variant="primary" onclick={runSweep}>{sweeping ? L.sweeping : L.sweep}</Button>
	</div>
	<PlayControls {stepper} />
{/if}
<div class="buttons">
	<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
</div>

<div class="main">
	<div class="plot">
		<p class="note">{L.barsTitle}</p>
		<Chart label={L.bars} height={260} margin={{ top: 8, right: 16, bottom: 40, left: 104 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([-W_RANGE, W_RANGE]).range([0, innerWidth])}
				{@const band = scaleBand<number>()
					.domain(L.features.map((_, j) => j))
					.range([0, innerHeight])
					.padding(0.25)}
				{@const bh = band.bandwidth() / (mode === 'model' ? 2 : 1)}
				<AxisX scale={x} {innerHeight} ticks={5} label={L.weightAxis} format={fmtNum} grid />
				<line class="zero" x1={x(0)} x2={x(0)} y1="0" y2={innerHeight} />
				{#each L.features as f, j (j)}
					{@const top = band(j) ?? 0}
					<text class="row-label" x="-8" y={top + band.bandwidth() / 2} dy="0.32em">{f}</text>
					<rect
						class="bar yours"
						x={Math.min(x(0), x(yours[j]))}
						y={top}
						width={Math.abs(x(yours[j]) - x(0))}
						height={bh}
					/>
					{#if mode === 'model'}
						<rect
							class="bar best"
							x={Math.min(x(0), x(bestW[j]))}
							y={top + bh}
							width={Math.abs(x(bestW[j]) - x(0))}
							height={bh}
						/>
					{/if}
					<line
						class="ols"
						x1={x(ols.weights[j])}
						x2={x(ols.weights[j])}
						y1={top - 3}
						y2={top + band.bandwidth() + 3}
					/>
				{/each}
			{/snippet}
		</Chart>
		<Legend items={barLegend} />

		{#if mode === 'model'}
			<p class="note">{L.pathTitle}</p>
			<Chart label={L.pathChart} height={220} margin={{ top: 8, right: 16, bottom: 36, left: 52 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const lo = Math.min(0, ...ols.weights) * 1.1}
					{@const hi = Math.max(0, ...ols.weights) * 1.1}
					{@const sx = scaleLinear().domain([0, MAX_BUDGET]).range([0, innerWidth])}
					{@const sy = scaleLinear().domain([lo, hi]).range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} ticks={5} grid format={fmtNum} />
					<AxisX scale={sx} {innerHeight} ticks={6} label={L.budgetAxis} format={fmtNum} />
					<RuleY value={0} yScale={sy} {innerWidth} dashed={false} color="var(--axis)" />
					{#each COLORS as color, j (j)}
						<Line
							points={[
								...regPath.map((p) => ({ x: p.budget, y: p.w[j] })),
								{ x: MAX_BUDGET, y: ols.weights[j] }
							]}
							xScale={sx}
							yScale={sy}
							{color}
							dashed={DASHED[j]}
						/>
					{/each}
					<RuleX value={budget} xScale={sx} {innerHeight} />
				{/snippet}
			</Chart>
			<Legend items={pathLegend} />
		{/if}
	</div>

	<div class="readout">
		<Scoreboard
			metric="MSE"
			yours={yourMse}
			best={mode === 'model' ? bestMse : null}
			format={fmtMse}
		/>
		<p class="note tabular">
			{fill(L.norm, { n: fmt(lang, norm(shownW), 1), t: fmt(lang, budget, 0) })}
		</p>
		{#if mode === 'manual' && outside}
			<p class="note warn">{L.projected}</p>
		{/if}
		{#if mode === 'model'}
			{#if constrained.alpha === 0}
				<p class="note">{L.unconstrained}</p>
			{/if}
			<p class="note strong">{zeros.length ? fill(L.zero, { list: list(zeros) }) : L.none}</p>
			<p class="note tabular">{fill(L.alpha, { m: modelName, a: alphaText })}</p>
			<p class="note">{orderText}</p>
		{/if}
	</div>
</div>

<style>
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.weights {
		grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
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
		display: grid;
		gap: 0.25rem;
	}
	.hint {
		margin: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.zero {
		stroke: var(--axis);
		stroke-width: 1;
	}
	.row-label {
		fill: var(--ink);
		font-size: 12px;
		text-anchor: end;
	}
	.bar.yours {
		fill: var(--series-3);
	}
	.bar.best {
		fill: var(--series-2);
	}
	.ols {
		stroke: var(--ink);
		stroke-width: 2.5;
		stroke-linecap: round;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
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
