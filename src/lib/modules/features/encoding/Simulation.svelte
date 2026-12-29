<!--
	Ordinal encoding: the codes are always 0, 1, 2, 3, and you choose which district gets which,
	i.e. the order. The algorithm tries all 24 orders and keeps the best.
-->
<script lang="ts">
	import { flip } from 'svelte/animate';
	import { scaleBand, scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitLinear, r2Linear } from '#lib/ml/linear.ts';
	import { codesFromOrder, oneHot, ordinalEncode, permutations } from '#lib/ml/features.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import DistrictChart from './DistrictChart.svelte';
	import {
		colors,
		districts,
		DISTRICTS,
		markerPath,
		names,
		rents,
		segment,
		sizeOnlyR2,
		sizes,
		type District
	} from './districts.ts';
	import { pythonOrdinal } from './python.ts';

	const text = {
		en: {
			slotsTitle: 'Your order: which district gets which code?',
			slotsHelp:
				'Drag a district onto another code, or focus it and use the arrow keys. The codes themselves stay 0, 1, 2, 3, only the order changes. The start, alphabetical order, is what OrdinalEncoder gives you.',
			code: 'code {c}',
			chip: '{n}, code {c}. Arrow keys move it.',
			legYours: 'your order',
			legAlgo: 'best order so far',
			equation: 'rent ≈ {b} + {s} · size {c} · code',
			stats: 'R² = {r}',
			sizeOnly: 'Size alone: R² = {r}.',
			metric: 'R²',
			bestAll: 'Best of all 24 orders',
			bestSoFar: 'Best order so far',
			barsTitle: 'All 24 orders, tried one by one',
			bars: 'Bar chart of R² for each of the 24 possible orders, in the order the algorithm tries them. Tried orders are filled.',
			trying: 'Order {i} of 24: {o}, R² = {r}.',
			best: 'Best so far: {o}, R² = {r}.',
			oneHot: 'one-hot',
			sizeLine: 'size alone',
			marks: '▲ your order · A = alphabetical (OrdinalEncoder)',
			gapNote:
				'Even the best order stays below one-hot encoding (R² = {r}, next section): with codes 0, 1, 2, 3 the steps between neighbouring districts must all be equal.'
		},
		de: {
			slotsTitle: 'Deine Reihenfolge: Welcher Stadtteil bekommt welchen Code?',
			slotsHelp:
				'Zieh einen Stadtteil auf einen anderen Code oder fokussiere ihn und nutze die Pfeiltasten. Die Codes selbst bleiben 0, 1, 2, 3, nur die Reihenfolge ändert sich. Der Start, die alphabetische Reihenfolge, ist das, was OrdinalEncoder dir gibt.',
			code: 'Code {c}',
			chip: '{n}, Code {c}. Mit den Pfeiltasten verschieben.',
			legYours: 'deine Reihenfolge',
			legAlgo: 'beste Reihenfolge bisher',
			equation: 'Miete ≈ {b} + {s} · Fläche {c} · Code',
			stats: 'R² = {r}',
			sizeOnly: 'Die Fläche allein: R² = {r}.',
			metric: 'R²',
			bestAll: 'Beste der 24 Reihenfolgen',
			bestSoFar: 'Beste Reihenfolge bisher',
			barsTitle: 'Alle 24 Reihenfolgen, eine nach der anderen',
			bars: 'Balkendiagramm des R² für jede der 24 möglichen Reihenfolgen, in der Reihenfolge, in der der Algorithmus sie ausprobiert. Ausprobierte Reihenfolgen sind gefüllt.',
			trying: 'Reihenfolge {i} von 24: {o}, R² = {r}.',
			best: 'Beste bisher: {o}, R² = {r}.',
			oneHot: 'One-Hot',
			sizeLine: 'nur Fläche',
			marks: '▲ deine Reihenfolge · A = alphabetisch (OrdinalEncoder)',
			gapNote:
				'Selbst die beste Reihenfolge bleibt unter der One-Hot-Kodierung (R² = {r}, nächster Abschnitt): Mit den Codes 0, 1, 2, 3 müssen die Schritte zwischen benachbarten Stadtteilen alle gleich groß sein.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const name = (d: District) => names[lang][d];
	const orderText = (o: readonly District[]) => o.map(name).join(' < ');

	function fitOrder(o: readonly District[]) {
		const codes = codesFromOrder(o);
		const code = ordinalEncode(districts, codes);
		const X = sizes.map((s, i) => [s, code[i]]);
		const model = fitLinear(X, rents);
		return { order: o, codes, model, r2: r2Linear(model, X, rents) };
	}

	/** All 24 orders, starting with the alphabetical one (OrdinalEncoder's default). */
	const orders = permutations(DISTRICTS).map(fitOrder);
	/** An order and its reverse fit equally well; on a tie, prefer the one with a positive code weight. */
	const better = (a: (typeof orders)[number], b: (typeof orders)[number]) =>
		a.r2 > b.r2 + 1e-9 ||
		(Math.abs(a.r2 - b.r2) <= 1e-9 && a.model.weights[1] > 0 && b.model.weights[1] < 0);
	const bestIndex = orders.reduce((b, o, i) => (better(o, orders[b]) ? i : b), 0);
	const oneHotR2 = (() => {
		const { Z } = oneHot(districts, DISTRICTS, 'first');
		const X = sizes.map((s, i) => [s, ...Z[i]]);
		return r2Linear(fitLinear(X, rents), X, rents);
	})();

	let mode = $state<'manual' | 'model'>('manual');
	let order = $state<District[]>([...DISTRICTS]);
	const yours = $derived(fitOrder(order));
	const yourIndex = $derived(orders.findIndex((o) => o.order.join() === order.join()));

	const stepper = new Stepper({ interval: 450 });
	stepper.load(orders.length, { play: false });
	$effect(() => () => stepper.pause());
	const bestSoFar = $derived.by(() => {
		let b = 0;
		for (let i = 1; i <= stepper.index; i++) if (better(orders[i], orders[b])) b = i;
		return b;
	});

	const lineSet = (f: ReturnType<typeof fitOrder>) =>
		DISTRICTS.map((d) =>
			segment(f.model.intercept + f.model.weights[1] * f.codes[d], f.model.weights[0])
		);

	// --- Moving districts between codes ---
	let slots = $state<HTMLDivElement>();
	let dragging = $state<District | null>(null);
	function moveTo(d: District, to: number) {
		const from = order.indexOf(d);
		if (to === from || to < 0 || to >= order.length) return;
		const next = order.slice();
		[next[from], next[to]] = [next[to], next[from]];
		order = next;
	}
	function onDrag(e: PointerEvent, d: District) {
		if (dragging !== d || !slots) return;
		const box = slots.getBoundingClientRect();
		const k = Math.floor(((e.clientX - box.left) / box.width) * order.length);
		moveTo(d, Math.min(order.length - 1, Math.max(0, k)));
	}
	function onKey(e: KeyboardEvent, d: District) {
		const i = order.indexOf(d);
		if (e.key === 'ArrowRight' || e.key === 'ArrowUp') moveTo(d, i + 1);
		else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') moveTo(d, i - 1);
		else return;
		e.preventDefault();
	}

	function reset() {
		order = [...DISTRICTS];
		stepper.load(orders.length, { play: false });
	}

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const signed = (v: number, d = 0) => (v < 0 ? '−' : '+') + ' ' + fmt(lang, Math.abs(v), d);
	const shown = $derived(mode === 'manual');
	const R2_DOMAIN: [number, number] = [0.4, 1];
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if shown}
		<div>
			<p class="subhead">{L.slotsTitle}</p>
			<div class="codes" aria-hidden="true">
				{#each [0, 1, 2, 3] as i (i)}<span>{fill(L.code, { c: i })}</span>{/each}
			</div>
			<div class="slots" bind:this={slots}>
				{#each order as d, i (d)}
					<button
						type="button"
						class="chip"
						class:dragging={dragging === d}
						animate:flip={{ duration: 160 }}
						aria-label={fill(L.chip, { n: name(d), c: i })}
						onpointerdown={(e) => {
							try {
								(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
							} catch {
								// synthetic pointers can't be captured
							}
							dragging = d;
						}}
						onpointermove={(e) => onDrag(e, d)}
						onpointerup={() => (dragging = null)}
						onpointercancel={() => (dragging = null)}
						onkeydown={(e) => onKey(e, d)}
					>
						<svg width="16" height="16" viewBox="-8 -8 16 16" aria-hidden="true"
							><path d={markerPath(d, 90)} fill={colors[d]} class="pt" /></svg
						>
						{name(d)}
					</button>
				{/each}
			</div>
			<p class="note">{L.slotsHelp}</p>
		</div>
	{:else}
		<PlayControls {stepper} />
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<DistrictChart
			lines={lineSet(shown ? yours : orders[bestSoFar])}
			color={shown ? 'var(--series-3)' : 'var(--series-2)'}
			legend={shown ? L.legYours : L.legAlgo}
		/>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yours={yours.r2}
				best={shown ? orders[bestIndex].r2 : orders[bestSoFar].r2}
				bestLabel={shown ? L.bestAll : L.bestSoFar}
				higherIsBetter
				tolerance={0.001}
				format={(v) => fmt(lang, v, 3)}
			/>
			{#if shown}
				<p class="eq tabular">
					{fill(L.equation, {
						b: fmt(lang, yours.model.intercept, 0),
						s: fmt(lang, yours.model.weights[0], 2),
						c: signed(yours.model.weights[1], 1)
					})}
				</p>
				<p class="note tabular">{fill(L.stats, { r: fmt(lang, yours.r2, 3) })}</p>
				<p class="note">{fill(L.sizeOnly, { r: fmt(lang, sizeOnlyR2, 3) })}</p>
			{:else}
				<p class="note tabular">
					{fill(L.trying, {
						i: stepper.index + 1,
						o: orderText(orders[stepper.index].order),
						r: fmt(lang, orders[stepper.index].r2, 3)
					})}
				</p>
				<p class="note tabular">
					<strong
						>{fill(L.best, {
							o: orderText(orders[bestSoFar].order),
							r: fmt(lang, orders[bestSoFar].r2, 3)
						})}</strong
					>
				</p>
			{/if}
		</div>
	</div>

	{#if !shown}
		<div>
			<p class="subhead">{L.barsTitle}</p>
			<Chart label={L.bars} height={190} margin={{ top: 10, right: 70, bottom: 26, left: 44 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleBand<number>()
						.domain(orders.map((_, i) => i))
						.range([0, innerWidth])
						.padding(0.2)}
					{@const y = scaleLinear().domain(R2_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} ticks={4} grid format={(v) => fmt(lang, v, 1)} />
					{#each orders as o, i (i)}
						{@const tried = i <= stepper.index}
						<rect
							class="bar"
							class:tried
							class:current={i === stepper.index}
							class:best={i === bestSoFar}
							x={x(i)}
							width={x.bandwidth()}
							y={y(o.r2)}
							height={innerHeight - y(o.r2)}
						/>
						{#if i === 0}
							<text class="mark" x={(x(i) ?? 0) + x.bandwidth() / 2} y={innerHeight + 16}>A</text>
						{/if}
						{#if i === yourIndex}
							<path
								class="you"
								d="M0,-5 L5,4 L-5,4 Z"
								transform="translate({(x(i) ?? 0) + x.bandwidth() / 2},{innerHeight + 8})"
							/>
						{/if}
					{/each}
					{#each [{ v: oneHotR2, l: L.oneHot }, { v: sizeOnlyR2, l: L.sizeLine }] as ref (ref.l)}
						<RuleY value={ref.v} yScale={y} {innerWidth} />
						<text class="reflab" x={innerWidth + 6} y={y(ref.v)} dy="0.32em">{ref.l}</text>
					{/each}
				{/snippet}
			</Chart>
			<p class="note">{L.marks}</p>
			<p class="note">{fill(L.gapNote, { r: fmt(lang, oneHotR2, 3) })}</p>
		</div>
	{/if}
</div>

<PythonPanel
	label={lang === 'de' ? 'Python-Code: ordinale Kodierung' : 'Python code: ordinal encoding'}
	code={pythonOrdinal({ sizes, districts, rents, order })}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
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
	.codes,
	.slots {
		display: grid;
		grid-template-columns: repeat(4, minmax(0, 1fr));
		gap: 0.5rem;
		max-width: 34rem;
	}
	.codes span {
		text-align: center;
		font-size: 0.8rem;
		color: var(--ink-2);
		font-variant-numeric: tabular-nums;
	}
	.chip {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 0.35rem;
		padding: 0.45rem 0.4rem;
		border: 1px solid var(--axis);
		border-radius: 8px;
		background: var(--surface-2);
		color: var(--ink);
		font: inherit;
		font-size: 0.9rem;
		font-weight: 600;
		cursor: grab;
		touch-action: none;
		user-select: none;
		min-width: 0;
		white-space: nowrap;
	}
	.chip:hover,
	.chip:focus-visible,
	.chip.dragging {
		border-color: var(--ink);
	}
	.chip.dragging {
		cursor: grabbing;
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 1.2;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.subhead {
		margin: 0 0 0.3rem;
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
	.bar {
		fill: none;
		stroke: var(--axis);
	}
	.bar.tried {
		fill: var(--series-2);
		fill-opacity: 0.45;
		stroke: none;
	}
	.bar.best {
		fill-opacity: 1;
	}
	.bar.current {
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	.reflab {
		font-size: 0.7rem;
		fill: var(--ink-2);
	}
	.mark {
		font-size: 0.7rem;
		font-weight: 700;
		fill: var(--ink-2);
		text-anchor: middle;
	}
	.you {
		fill: var(--series-3);
		stroke: var(--surface);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
