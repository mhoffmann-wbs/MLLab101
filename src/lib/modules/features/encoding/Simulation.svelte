<script lang="ts">
	import {
		scaleLinear,
		symbol,
		symbolCircle,
		symbolDiamond,
		symbolSquare,
		symbolTriangle
	} from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitLinear, predictRow, r2Linear, type LinearModel } from '#lib/ml/linear.ts';
	import { oneHot, ordinalEncode, type Drop } from '#lib/ml/features.ts';
	import { DISTRICT_PREMIUM, DISTRICTS, districtFlats, type District } from '#lib/data/features.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const text = {
		en: {
			names: { Harbour: 'Harbour', Hillside: 'Hillside', Market: 'Market', Station: 'Station' },
			xAxis: 'Living area (m²)',
			yAxis: 'Rent per month (€)',
			chart:
				'Scatter plot of flat size against rent. Each district has its own marker shape and colour. Four parallel lines show the model for each district.',
			codeChart:
				'Number line from minus three to three with one draggable dot per district: the code you give that district.',
			codeTitle: 'Your code for each district',
			codeHelp:
				'Drag a dot, or focus it and use the arrow keys (Shift for bigger steps). Alphabetical order, 0 to 3, is what OrdinalEncoder gives you.',
			codeLabel: '{n}: code {c}',
			legYours: 'your codes',
			legAlgo: 'one-hot (algorithm)',
			equationYours: 'rent ≈ {b} + {s} · size {c} · code',
			stats: 'R² = {r}, RMSE = {e} €',
			sizeOnly: 'Size alone: R² = {r}.',
			metric: 'R²',
			spacing: 'Codes for the lines, lowest to highest: {list}.',
			dropLabel: 'Drop a column',
			dropNone: 'none',
			dropFirst: 'first (Harbour)',
			tableTitle: 'The encoded table (first 8 flats)',
			colSize: 'size',
			colDistrict: 'district',
			colIs: 'is {n}',
			coefTitle: 'What the model learned',
			coefIntercept: 'intercept',
			coefSize: 'size (€ per m²)',
			colCoef: 'coefficient',
			colVs: 'vs. Market',
			colTrue: 'true',
			baseline: 'baseline (dropped)',
			reveal: 'Show the true premiums',
			revealOn: 'show',
			revealOff: 'hide',
			trapNone:
				'With all four columns and an intercept, the columns always add up to 1: they carry the same information as the intercept. This is the dummy variable trap. The solution is no longer unique, so scikit-learn picks the one with the smallest weights, and the shifts are shared between intercept and columns.',
			trapFirst:
				'With Harbour dropped, the intercept is the Harbour rent for a flat of size 0 and every other coefficient is a difference from Harbour. The predictions are the same as with all four columns.',
			same: 'Either way the four lines and R² do not change, only how the shift is split between the intercept and the columns.',
			vsNote:
				'The column "vs. Market" is each coefficient minus Market’s: the shifts relative to Market, whatever the split.'
		},
		de: {
			names: { Harbour: 'Hafen', Hillside: 'Am Hang', Market: 'Markt', Station: 'Bahnhof' },
			xAxis: 'Wohnfläche (m²)',
			yAxis: 'Miete pro Monat (€)',
			chart:
				'Streudiagramm von Wohnfläche gegen Miete. Jeder Stadtteil hat eine eigene Markerform und Farbe. Vier parallele Geraden zeigen das Modell für jeden Stadtteil.',
			codeChart:
				'Zahlengerade von minus drei bis drei mit einem verschiebbaren Punkt pro Stadtteil: der Code, den du diesem Stadtteil gibst.',
			codeTitle: 'Dein Code für jeden Stadtteil',
			codeHelp:
				'Zieh einen Punkt oder fokussiere ihn und nutze die Pfeiltasten (mit Umschalt für größere Schritte). Alphabetisch, 0 bis 3, ist das, was OrdinalEncoder dir gibt.',
			codeLabel: '{n}: Code {c}',
			legYours: 'deine Codes',
			legAlgo: 'One-Hot (Algorithmus)',
			equationYours: 'Miete ≈ {b} + {s} · Fläche {c} · Code',
			stats: 'R² = {r}, RMSE = {e} €',
			sizeOnly: 'Die Fläche allein: R² = {r}.',
			metric: 'R²',
			spacing: 'Codes der Geraden, von unten nach oben: {list}.',
			dropLabel: 'Spalte weglassen',
			dropNone: 'keine',
			dropFirst: 'die erste (Hafen)',
			tableTitle: 'Die kodierte Tabelle (erste 8 Wohnungen)',
			colSize: 'Fläche',
			colDistrict: 'Stadtteil',
			colIs: 'ist {n}',
			coefTitle: 'Was das Modell gelernt hat',
			coefIntercept: 'Achsenabschnitt',
			coefSize: 'Fläche (€ pro m²)',
			colCoef: 'Koeff.',
			colVs: 'zu Markt',
			colTrue: 'wahr',
			baseline: 'Basis (weggelassen)',
			reveal: 'Wahre Aufschläge zeigen',
			revealOn: 'zeigen',
			revealOff: 'verbergen',
			trapNone:
				'Mit allen vier Spalten und einem Achsenabschnitt ergeben die Spalten immer zusammen 1: Sie tragen dieselbe Information wie der Achsenabschnitt. Das ist die Dummy-Variablen-Falle. Die Lösung ist nicht mehr eindeutig, daher wählt scikit-learn die mit den kleinsten Gewichten, und die Verschiebungen verteilen sich auf Achsenabschnitt und Spalten.',
			trapFirst:
				'Ist Hafen weggelassen, ist der Achsenabschnitt die Hafen-Miete einer Wohnung der Größe 0, und jeder andere Koeffizient ist ein Unterschied zu Hafen. Die Vorhersagen sind dieselben wie mit allen vier Spalten.',
			same: 'So oder so ändern sich die vier Geraden und das R² nicht, nur die Aufteilung der Verschiebung auf Achsenabschnitt und Spalten.',
			vsNote:
				'Die Spalte „zu Markt“ ist jeder Koeffizient minus der von Markt: die Verschiebungen relativ zu Markt, egal wie aufgeteilt wurde.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const name = (d: District) => L.names[d];

	const data = districtFlats();
	const sizes = data.map((d) => d.size);
	const districts = data.map((d) => d.district as string);
	const rents = data.map((d) => d.rent);
	const SIZE_DOMAIN: [number, number] = [20, 120];
	const RENT_DOMAIN: [number, number] = [550, 1750];
	const CODE_DOMAIN: [number, number] = [-3, 3];

	const colors: Record<District, string> = {
		Harbour: 'var(--series-1)',
		Hillside: 'var(--series-4)',
		Market: 'var(--series-7)',
		Station: 'var(--series-5)'
	};
	const shapes = {
		Harbour: symbolCircle,
		Hillside: symbolSquare,
		Market: symbolTriangle,
		Station: symbolDiamond
	};
	const markerPath = (d: District, size = 64) => symbol(shapes[d], size)() ?? '';

	const DEFAULT_CODES: Record<District, number> = {
		Harbour: 0,
		Hillside: 1,
		Market: 2,
		Station: 3
	};
	const loneCodes = () => ({ ...DEFAULT_CODES });

	let mode = $state<'manual' | 'model'>('manual');
	let codes = $state<Record<District, number>>(loneCodes());
	let drop = $state<Drop>('none');
	let reveal = $state<'on' | 'off'>('off');

	const sizeCol = sizes.map((s) => [s]);
	const ordX = $derived(sizes.map((s, i) => [s, ordinalEncode([districts[i]], codes)[0]]));
	const yours = $derived(fitLinear(ordX, rents));
	const yoursR2 = $derived(r2Linear(yours, ordX, rents));
	const yoursRmse = $derived(rmse(yours, ordX));

	function rmse(m: LinearModel, X: number[][]) {
		let s = 0;
		for (let i = 0; i < X.length; i++) s += (rents[i] - predictRow(m, X[i])) ** 2;
		return Math.sqrt(s / X.length);
	}

	const sizeOnlyR2 = r2Linear(fitLinear(sizeCol, rents), sizeCol, rents);

	// One-hot with all four columns is the reference score and the lines shown: dropping a
	// column gives the same predictions, so the drop switch only changes how they are split.
	const oh = $derived.by(() => {
		const { Z, names } = oneHot(districts, DISTRICTS, drop);
		const X = sizes.map((s, i) => [s, ...Z[i]]);
		const model = fitLinear(X, rents);
		return { Z, names, X, model, r2: r2Linear(model, X, rents), rmse: rmse(model, X) };
	});
	/** Shift of each district in the model, including the dropped one (0 + intercept). */
	const shift = $derived(
		Object.fromEntries(
			DISTRICTS.map((d) => {
				const k = oh.names.indexOf(d);
				return [d, k < 0 ? 0 : oh.model.weights[1 + k]];
			})
		) as Record<District, number>
	);
	const vsMarket = $derived(
		Object.fromEntries(DISTRICTS.map((d) => [d, shift[d] - shift.Market])) as Record<
			District,
			number
		>
	);

	/** Line of rent against size for one district, clipped to the plot's rent range. */
	function segment(b: number, w: number) {
		const [x0, x1] = SIZE_DOMAIN;
		const [lo, hi] = RENT_DOMAIN;
		const at = (x: number) => b + w * x;
		let a = x0;
		let e = x1;
		if (Math.abs(w) < 1e-12)
			return b >= lo && b <= hi
				? [
						{ x: a, y: b },
						{ x: e, y: b }
					]
				: [];
		const xa = (lo - b) / w;
		const xb = (hi - b) / w;
		a = Math.max(a, Math.min(xa, xb));
		e = Math.min(e, Math.max(xa, xb));
		return a < e
			? [
					{ x: a, y: at(a) },
					{ x: e, y: at(e) }
				]
			: [];
	}

	function dodge(ys: (number | null)[], gap = 13): (number | null)[] {
		const idx = ys.map((_, i) => i).filter((i) => ys[i] !== null);
		idx.sort((a, b) => (ys[a] as number) - (ys[b] as number));
		const out = [...ys];
		let prev = -Infinity;
		for (const i of idx) {
			out[i] = Math.max(ys[i] as number, prev + gap);
			prev = out[i] as number;
		}
		return out;
	}

	// --- Draggable codes ---
	let strip = $state<SVGRectElement>();
	let dragging = $state<District | null>(null);
	const STEP = 0.1;
	const snap = (v: number) =>
		Math.min(
			CODE_DOMAIN[1],
			Math.max(CODE_DOMAIN[0], Number((Math.round(v / STEP) * STEP).toFixed(1)))
		);
	function setCode(d: District, v: number) {
		if (codes[d] !== v) codes[d] = v;
	}
	function onKey(e: KeyboardEvent, d: District) {
		const k = e.shiftKey ? 10 * STEP : STEP;
		if (e.key === 'ArrowRight' || e.key === 'ArrowUp') setCode(d, snap(codes[d] + k));
		else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') setCode(d, snap(codes[d] - k));
		else return;
		e.preventDefault();
	}
	function drag(e: PointerEvent, d: District, innerWidth: number) {
		if (dragging !== d || !strip) return;
		const box = strip.getBoundingClientRect();
		const v =
			CODE_DOMAIN[0] + ((e.clientX - box.left) / box.width) * (CODE_DOMAIN[1] - CODE_DOMAIN[0]);
		void innerWidth;
		setCode(d, snap(v));
	}

	function reset() {
		codes = loneCodes();
		drop = 'none';
		reveal = 'off';
	}

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.7, 280), 400)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const dropOptions = $derived([
		{ value: 'none' as const, label: L.dropNone },
		{ value: 'first' as const, label: L.dropFirst }
	]);
	const revealOptions = $derived([
		{ value: 'off' as const, label: L.revealOff },
		{ value: 'on' as const, label: L.revealOn }
	]);

	const fmtNum = (v: number) => String(v);
	const signed = (v: number, d = 0) => (v < 0 ? '−' : '+') + ' ' + fmt(lang, Math.abs(v), d);
	const sgn = (v: number, d = 0) => (v < 0 ? '−' : '+') + fmt(lang, Math.abs(v), d);

	const algoLines = $derived(
		DISTRICTS.map((d) => segment(oh.model.intercept + shift[d], oh.model.weights[0]))
	);
	const yourLines = $derived(
		DISTRICTS.map((d) => segment(yours.intercept + yours.weights[1] * codes[d], yours.weights[0]))
	);
	const orderedCodes = $derived(
		DISTRICTS.slice()
			.sort((a, b) => codes[a] - codes[b])
			.map((d) => `${name(d)} ${fmt(lang, codes[d], 1)}`)
			.join(' · ')
	);
	const maxBar = $derived(Math.max(...DISTRICTS.map((d) => Math.abs(shift[d])), 1) * 1.05);
	const shown = $derived(mode === 'manual');
</script>

<div class="panel sim">
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	{#if mode === 'manual'}
		<div class="codes">
			<p class="subhead">{L.codeTitle}</p>
			<Chart label={L.codeChart} height={170} margin={{ top: 6, right: 24, bottom: 30, left: 86 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const cx = scaleLinear().domain(CODE_DOMAIN).range([0, innerWidth])}
					{@const rowH = innerHeight / DISTRICTS.length}
					<AxisX scale={cx} {innerHeight} ticks={7} format={(v) => fmt(lang, v, 0)} />
					<rect
						bind:this={strip}
						width={innerWidth}
						height={innerHeight}
						fill="transparent"
						role="presentation"
					/>
					{#each DISTRICTS as d, i (d)}
						{@const cy = rowH * (i + 0.5)}
						<line class="rail" x1="0" x2={innerWidth} y1={cy} y2={cy} />
						<text class="rowlab" x="-10" y={cy} dy="0.32em" text-anchor="end">{name(d)}</text>
						<path
							class="knob"
							class:dragging={dragging === d}
							d={markerPath(d, 160)}
							transform="translate({cx(codes[d])},{cy})"
							fill={colors[d]}
							tabindex="0"
							role="slider"
							aria-valuenow={codes[d]}
							aria-valuemin={CODE_DOMAIN[0]}
							aria-valuemax={CODE_DOMAIN[1]}
							aria-valuetext={fill(L.codeLabel, { n: name(d), c: fmt(lang, codes[d], 1) })}
							aria-label={fill(L.codeLabel, { n: name(d), c: fmt(lang, codes[d], 1) })}
							onpointerdown={(e) => {
								try {
									(e.currentTarget as SVGPathElement).setPointerCapture(e.pointerId);
								} catch {
									// synthetic pointers can't be captured
								}
								dragging = d;
								drag(e, d, innerWidth);
							}}
							onpointermove={(e) => drag(e, d, innerWidth)}
							onpointerup={() => (dragging = null)}
							onpointercancel={() => (dragging = null)}
							onkeydown={(e) => onKey(e, d)}
						/>
						<text class="codeval tabular" x={cx(codes[d])} y={cy - 13} text-anchor="middle"
							>{fmt(lang, codes[d], 1)}</text
						>
					{/each}
				{/snippet}
			</Chart>
			<p class="note">{L.codeHelp}</p>
		</div>
	{:else}
		<div class="controls">
			<div class="field">
				<span class="label">{L.dropLabel}</span>
				<SegmentedControl label={L.dropLabel} options={dropOptions} bind:value={drop} />
			</div>
			<div class="field">
				<span class="label">{L.reveal}</span>
				<SegmentedControl label={L.reveal} options={revealOptions} bind:value={reveal} />
			</div>
		</div>
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={L.chart}
				height={chartHeight}
				margin={{ top: 16, right: 76, bottom: 44, left: 62 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(SIZE_DOMAIN).range([0, innerWidth])}
					{@const y = scaleLinear().domain(RENT_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} label={L.yAxis} grid format={fmtNum} />
					<AxisX scale={x} {innerHeight} label={L.xAxis} ticks={6} format={fmtNum} />
					{@const lines = shown ? yourLines : algoLines}
					{@const labs = dodge(lines.map((p) => (p.length ? y(p[1].y) : null)))}
					{#each DISTRICTS as d, k (d)}
						{@const pts = lines[k]}
						<Line
							points={pts}
							xScale={x}
							yScale={y}
							color={shown ? 'var(--series-3)' : 'var(--series-2)'}
							width={2.5}
						/>
						{#if pts.length}
							<text class="lab" class:model={!shown} x={x(pts[1].x) + 5} y={labs[k]} dy="0.32em"
								>{name(d)}</text
							>
						{/if}
					{/each}
					{#each data as d, i (i)}
						<path
							class="pt"
							d={markerPath(d.district)}
							transform="translate({x(d.size)},{y(d.rent)})"
							fill={colors[d.district]}
						/>
					{/each}
				{/snippet}
			</Chart>
			<ul class="legend">
				{#each DISTRICTS as d (d)}
					<li>
						<svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true"
							><path d={markerPath(d, 60)} fill={colors[d]} class="pt" /></svg
						>{name(d)}
					</li>
				{/each}
				<li>
					<svg width="22" height="14" viewBox="0 0 22 14" aria-hidden="true"
						><line
							x1="1"
							x2="21"
							y1="7"
							y2="7"
							stroke={shown ? 'var(--series-3)' : 'var(--series-2)'}
							stroke-width="2.5"
						/></svg
					>{shown ? L.legYours : L.legAlgo}
				</li>
			</ul>
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.metric}
				yours={yoursR2}
				best={oh.r2}
				bestLabel={t(lang, 'fit.model')}
				higherIsBetter
				tolerance={0.01}
				format={(v) => fmt(lang, v, 3)}
			/>
			{#if shown}
				<p class="eq tabular">
					{fill(L.equationYours, {
						b: fmt(lang, yours.intercept, 0),
						s: fmt(lang, yours.weights[0], 2),
						c: signed(yours.weights[1], 1)
					})}
				</p>
				<p class="note tabular">
					{fill(L.stats, { r: fmt(lang, yoursR2, 3), e: fmt(lang, yoursRmse, 0) })}
				</p>
				<p class="note">{fill(L.sizeOnly, { r: fmt(lang, sizeOnlyR2, 3) })}</p>
				<p class="note">{fill(L.spacing, { list: orderedCodes })}</p>
			{:else}
				<p class="note tabular">
					{fill(L.stats, { r: fmt(lang, oh.r2, 3), e: fmt(lang, oh.rmse, 0) })}
				</p>
			{/if}
		</div>
	</div>

	{#if !shown}
		<div class="algo">
			<div>
				<p class="subhead">{L.tableTitle}</p>
				<div class="scroll">
					<table class="tab tabular">
						<thead>
							<tr>
								<th>{L.colSize}</th>
								<th>{L.colDistrict}</th>
								{#each oh.names as n (n)}
									<th class="num">{fill(L.colIs, { n: name(n as District) })}</th>
								{/each}
							</tr>
						</thead>
						<tbody>
							{#each data.slice(0, 8) as r, i (i)}
								<tr>
									<td>{r.size}</td>
									<td>{name(r.district)}</td>
									{#each oh.Z[i] as v, j (j)}
										<td class="num" class:on={v === 1}>{v}</td>
									{/each}
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			</div>

			<div>
				<p class="subhead">{L.coefTitle}</p>
				<p class="note tabular">
					{L.coefIntercept}: <strong>{fmt(lang, oh.model.intercept, 0)} €</strong> · {L.coefSize}:
					<strong>{fmt(lang, oh.model.weights[0], 2)}</strong>
				</p>
				<table class="coef tabular">
					<thead>
						<tr>
							<th></th>
							<th>{L.colCoef}</th>
							<th></th>
							<th class="num">{L.colVs}</th>
							{#if reveal === 'on'}<th class="num">{L.colTrue}</th>{/if}
						</tr>
					</thead>
					<tbody>
						{#each DISTRICTS as d (d)}
							{@const isDropped = drop === 'first' && d === DISTRICTS[0]}
							<tr>
								<th scope="row">{name(d)}</th>
								<td class="num">{isDropped ? '–' : sgn(shift[d])}</td>
								<td class="barcell">
									{#if isDropped}
										<span class="note">{L.baseline}</span>
									{:else}
										<div class="track">
											<div
												class="bar"
												class:neg={shift[d] < 0}
												style:width="{(Math.abs(shift[d]) / maxBar) * 50}%"
												style:left={shift[d] < 0
													? `${50 - (Math.abs(shift[d]) / maxBar) * 50}%`
													: '50%'}
											></div>
										</div>
									{/if}
								</td>
								<td class="num">{sgn(vsMarket[d])}</td>
								{#if reveal === 'on'}<td class="num">{sgn(DISTRICT_PREMIUM[d])}</td>{/if}
							</tr>
						{/each}
					</tbody>
				</table>
				<p class="note">{L.vsNote}</p>
			</div>
			<p class="note">{drop === 'none' ? L.trapNone : L.trapFirst} {L.same}</p>
		</div>
	{/if}
</div>

<PythonPanel
	code={python({
		sizes,
		districts,
		rents,
		categories: [...DISTRICTS],
		codes,
		drop
	})}
/>

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 2rem;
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
		stroke: var(--surface);
		stroke-width: 1.2;
	}
	.knob {
		stroke: var(--surface);
		stroke-width: 2;
		cursor: grab;
		touch-action: none;
	}
	.knob:hover,
	.knob:focus-visible,
	.knob.dragging {
		stroke: var(--ink);
	}
	.knob.dragging {
		cursor: grabbing;
	}
	.knob:focus {
		outline: none;
	}
	.rail {
		stroke: var(--axis);
		stroke-width: 2;
		stroke-linecap: round;
	}
	.rowlab {
		font-size: 0.78rem;
		fill: var(--ink-2);
		font-weight: 600;
	}
	.codeval {
		font-size: 0.7rem;
		fill: var(--ink-2);
	}
	.lab {
		font-size: 0.72rem;
		font-weight: 600;
		fill: var(--ink-2);
	}
	.lab.model {
		fill: var(--series-2-ink);
	}
	.legend {
		list-style: none;
		margin: 0.3rem 0 0;
		padding: 0;
		display: flex;
		flex-wrap: wrap;
		gap: 0.3rem 1rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.legend li {
		display: flex;
		align-items: center;
		gap: 0.35rem;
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
	.algo {
		display: grid;
		grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.algo > .note:last-child {
		grid-column: 1 / -1;
	}
	.scroll {
		overflow-x: auto;
	}
	table {
		border-collapse: collapse;
		font-size: 0.85rem;
		width: 100%;
	}
	th,
	td {
		padding: 0.2rem 0.5rem;
		text-align: left;
		border-bottom: 1px solid var(--axis);
		font-weight: 400;
		white-space: nowrap;
	}
	thead th {
		font-weight: 600;
		color: var(--ink-2);
	}
	tbody th {
		font-weight: 600;
	}
	.num {
		text-align: right;
	}
	td.on {
		font-weight: 700;
		color: var(--series-2-ink);
	}
	.barcell {
		width: 40%;
		min-width: 110px;
	}
	.track {
		position: relative;
		height: 0.9rem;
	}
	.track::before {
		content: '';
		position: absolute;
		left: 50%;
		top: 0;
		bottom: 0;
		width: 1px;
		background: var(--ink-2);
	}
	.bar {
		position: absolute;
		top: 2px;
		bottom: 2px;
		background: var(--series-2);
		border-radius: 2px;
	}
	@media (max-width: 720px) {
		.main,
		.algo {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
