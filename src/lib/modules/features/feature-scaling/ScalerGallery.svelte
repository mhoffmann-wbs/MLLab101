<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { EXTREME_INCOMES, householdIncomes } from '#lib/data/features.ts';
	import {
		fitMinMax,
		fitPower,
		fitQuantile,
		fitRobust,
		fitStandard,
		percentile,
		type PowerMethod,
		type QuantileOutput,
		type ScalerKind
	} from '#lib/ml/scalers.ts';
	import { binValues } from '#lib/viz/bins.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Button from '#lib/ui/Button.svelte';
	import Formula from '#lib/ui/Formula.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { scalerPython } from './python.ts';

	const text = {
		en: {
			scaler: 'Scaler',
			extremes: 'The three highest incomes',
			with: 'included',
			without: 'removed',
			qOutput: 'Output distribution',
			uniform: 'uniform',
			normal: 'normal',
			pMethod: 'Method',
			probe: 'Follow one income through the scaler',
			inAxis: 'Yearly household income x (k€)',
			outAxis: 'scaled value x′',
			chart:
				'Transfer curve of the chosen scaler: income on the horizontal axis, scaled value on the vertical axis. A histogram of the incomes sits below the curve and a histogram of the scaled values to its right. Dashed lines follow one income through the curve. For the two transformers a line over the scaled histogram shows the target shape: flat for uniform, a bell curve for normal.',
			legCurve: 'x → x′',
			legIn: 'incomes',
			legOut: 'scaled values',
			legProbe: 'followed income',
			legTarget: 'target shape',
			fitted: 'Fitted on the {n} incomes',
			out: 'Scaled column',
			min: 'min',
			median: 'median',
			max: 'max',
			mean: 'mean',
			sd: 'sd',
			iqr: 'IQR',
			probeOut: '{x} k€ becomes {z}.',
			extremesLand: 'The three highest incomes land at {list}.',
			bulk: 'The middle half of the incomes spans {w} of the {range} units on the scaled axis.',
			allTitle: 'All five on the same incomes',
			all: 'Dot plots of the scaled incomes for each of the five scalers, each row on its own axis. The three highest incomes are hollow; a vertical line marks the followed income.',
			rowNote:
				'Each row has its own axis. Look at the shape: where do the bulk and the three highest incomes end up?',
			names: {
				standard: 'StandardScaler',
				minmax: 'MinMaxScaler',
				robust: 'RobustScaler',
				quantile: 'QuantileTransformer',
				power: 'PowerTransformer'
			}
		},
		de: {
			scaler: 'Skalierer',
			extremes: 'Die drei höchsten Einkommen',
			with: 'dabei',
			without: 'entfernt',
			qOutput: 'Zielverteilung',
			uniform: 'gleichverteilt',
			normal: 'normalverteilt',
			pMethod: 'Methode',
			probe: 'Ein Einkommen durch den Skalierer verfolgen',
			inAxis: 'Jährliches Haushaltseinkommen x (Tsd. €)',
			outAxis: 'skalierter Wert x′',
			chart:
				'Übertragungskurve des gewählten Skalierers: Einkommen auf der waagrechten Achse, skalierter Wert auf der senkrechten. Unter der Kurve ein Histogramm der Einkommen, rechts daneben eines der skalierten Werte. Gestrichelte Linien verfolgen ein Einkommen durch die Kurve. Bei den beiden Transformern zeigt eine Linie über dem Histogramm der skalierten Werte die Zielverteilung: flach für gleichverteilt, eine Glockenkurve für normalverteilt.',
			legCurve: 'x → x′',
			legIn: 'Einkommen',
			legOut: 'skalierte Werte',
			legProbe: 'verfolgtes Einkommen',
			legTarget: 'Zielverteilung',
			fitted: 'Angepasst an die {n} Einkommen',
			out: 'Skalierte Spalte',
			min: 'Min.',
			median: 'Median',
			max: 'Max.',
			mean: 'Mittel',
			sd: 'Std.-Abw.',
			iqr: 'IQR',
			probeOut: '{x} Tsd. € wird zu {z}.',
			extremesLand: 'Die drei höchsten Einkommen landen bei {list}.',
			bulk: 'Die mittlere Hälfte der Einkommen nimmt {w} der {range} Einheiten der skalierten Achse ein.',
			allTitle: 'Alle fünf auf denselben Einkommen',
			all: 'Punktdiagramme der skalierten Einkommen für jeden der fünf Skalierer, jede Zeile mit eigener Achse. Die drei höchsten Einkommen sind hohl; eine senkrechte Linie markiert das verfolgte Einkommen.',
			rowNote:
				'Jede Zeile hat ihre eigene Achse. Achte auf die Form: Wo landen die Masse und die drei höchsten Einkommen?',
			names: {
				standard: 'StandardScaler',
				minmax: 'MinMaxScaler',
				robust: 'RobustScaler',
				quantile: 'QuantileTransformer',
				power: 'PowerTransformer'
			}
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const KINDS: ScalerKind[] = ['standard', 'minmax', 'robust', 'quantile', 'power'];
	const regular = householdIncomes();

	let kind = $state<ScalerKind>('standard');
	let extremes = $state<'with' | 'without'>('with');
	let qOutput = $state<QuantileOutput>('uniform');
	let pMethod = $state<PowerMethod>('yeo-johnson');
	let logProbe = $state(2);
	const PROBE_MIN = 10;

	const data = $derived(extremes === 'with' ? [...regular, ...EXTREME_INCOMES] : regular);
	const isExtreme = (i: number) => i >= regular.length;
	const probe = $derived(Math.round(10 ** logProbe));
	const xMax = $derived(extremes === 'with' ? 820 : 190);
	const xDomain = $derived<[number, number]>([5, xMax]);

	function fitKind(k: ScalerKind, x: number[]) {
		switch (k) {
			case 'standard':
				return fitStandard(x);
			case 'minmax':
				return fitMinMax(x);
			case 'robust':
				return fitRobust(x);
			case 'quantile':
				return fitQuantile(x, { output: qOutput });
			case 'power':
				return fitPower(x, { method: pMethod });
		}
	}
	const all = $derived(KINDS.map((k) => fitKind(k, data)));
	const model = $derived(all[KINDS.indexOf(kind)]);
	const Z = $derived(data.map(model.transform));

	/** The curve over the input domain, with every data value as a sample so the quantile kinks are exact. */
	const curve = $derived.by(() => {
		const [a, b] = xDomain;
		const xs = Array.from({ length: 300 }, (_, i) => a + ((b - a) * i) / 299);
		const all = [...new Set([...xs, ...data])].sort((p, q) => p - q);
		return all.map((x) => ({ x, y: model.transform(x) }));
	});
	const isLinear = $derived(kind === 'standard' || kind === 'minmax' || kind === 'robust');
	// Linear scalers show the curve over the whole income axis. For the transformers the axis covers
	// the scaled data (the power curve dives far below it for incomes under the minimum), so their
	// histogram gets the full height; the curve is clipped to the plot.
	const yDomain = $derived.by<[number, number]>(() => {
		const ys = isLinear ? curve.map((p) => p.y) : Z;
		let lo = Math.min(...ys);
		let hi = Math.max(...ys);
		if (kind === 'minmax' || (kind === 'quantile' && qOutput === 'uniform')) {
			lo = Math.min(lo, 0);
			hi = Math.max(hi, 1);
		}
		const pad = (hi - lo) * 0.05;
		return [lo - pad, hi + pad];
	});

	/** Inner edges of `n` equal-width bins over a domain (a plain count lets d3 snap to "nice" edges, so the bar count would jump). */
	function equalEdges([a, b]: [number, number], n: number): number[] {
		return Array.from({ length: n - 1 }, (_, i) => a + ((b - a) * (i + 1)) / n);
	}
	const BINS = 40;
	const inEdges = $derived(equalEdges(xDomain, BINS));
	const inBins = $derived(binValues(data, inEdges, xDomain));
	// Linear scalers get the input bins mapped through the scaler, so the output histogram is the
	// input histogram relabelled; the others get the same number of equal-width bins over the output axis.
	// The transformers aim at a target shape, so their bins are sized for 60 points and the target is
	// drawn on top: 10 bins of 0.1 on [0, 1] for uniform, bins of 0.5 aligned at 0 for normal.
	const target = $derived<'uniform' | 'normal' | null>(
		isLinear ? null : kind === 'quantile' && qOutput === 'uniform' ? 'uniform' : 'normal'
	);
	const outWidth = $derived(target === 'uniform' ? 0.1 : 0.5);
	const outBins = $derived.by(() => {
		if (isLinear) {
			return binValues(Z, inEdges.map(model.transform), [
				model.transform(xDomain[0]),
				model.transform(xDomain[1])
			]);
		}
		const w = outWidth;
		const lo = target === 'uniform' ? 0 : Math.floor(Math.min(...Z) / w - 1e-9) * w;
		const hi = target === 'uniform' ? 1 : Math.ceil(Math.max(...Z) / w + 1e-9) * w;
		const n = Math.round((hi - lo) / w);
		return binValues(Z, equalEdges([lo, hi], n), [lo, hi]);
	});
	/** Expected count per bin under the target shape, as points (value, count) along the output axis. */
	const targetCurve = $derived.by(() => {
		if (!target) return [];
		const n = Z.length;
		if (target === 'uniform') {
			return [
				{ v: 0, c: n * outWidth },
				{ v: 1, c: n * outWidth }
			];
		}
		const [a, b] = yDomain;
		return Array.from({ length: 121 }, (_, i) => {
			const v = a + ((b - a) * i) / 120;
			return { v, c: (n * outWidth * Math.exp(-0.5 * v * v)) / Math.sqrt(2 * Math.PI) };
		});
	});

	const stats = $derived.by(() => {
		const m = Z.reduce((a, b) => a + b, 0) / Z.length;
		const sd = Math.sqrt(Z.reduce((a, b) => a + (b - m) ** 2, 0) / Z.length);
		return {
			min: Math.min(...Z),
			median: percentile(Z, 50),
			max: Math.max(...Z),
			mean: m,
			sd,
			iqr: percentile(Z, 75) - percentile(Z, 25)
		};
	});

	const f2 = (v: number) => fmt(lang, Math.abs(v) < 0.005 ? 0 : v, 2);
	const f1 = (v: number) => fmt(lang, v, 1);
	const fTick = (v: number) => v.toLocaleString(lang, { maximumFractionDigits: 2 });

	const formula = $derived.by(() => {
		switch (kind) {
			case 'standard':
				return String.raw`x' = \frac{x - \bar{x}}{s}`;
			case 'minmax':
				return String.raw`x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}`;
			case 'robust':
				return lang === 'de'
					? String.raw`x' = \frac{x - \operatorname{Median}}{Q_{75} - Q_{25}}`
					: String.raw`x' = \frac{x - \operatorname{median}}{Q_{75} - Q_{25}}`;
			case 'quantile':
				return qOutput === 'uniform'
					? String.raw`x' = \hat F(x)`
					: String.raw`x' = \Phi^{-1}\big(\hat F(x)\big)`;
			case 'power':
				return pMethod === 'yeo-johnson'
					? String.raw`x' = \operatorname{std}\!\left(\frac{(x+1)^{\lambda} - 1}{\lambda}\right)`
					: String.raw`x' = \operatorname{std}\!\left(\frac{x^{\lambda} - 1}{\lambda}\right)`;
		}
	});
	const params = $derived.by(() => {
		const m = model;
		switch (m.kind) {
			case 'standard':
				return `x̄ = ${f1(m.mean)}, s = ${f1(m.sd)}`;
			case 'minmax':
				return `min = ${f1(m.min)}, max = ${f1(m.max)}`;
			case 'robust':
				return `${L.median} = ${f1(m.median)}, Q₂₅ = ${f1(m.qLo)}, Q₇₅ = ${f1(m.qHi)}`;
			case 'quantile':
				return lang === 'de'
					? `${m.quantiles.length} Quantile der ${data.length} Werte`
					: `${m.quantiles.length} quantiles of the ${data.length} values`;
			case 'power':
				return `λ = ${fmt(lang, m.lambda, 3)}`;
		}
	});

	const kindOptions = KINDS.map((k) => ({ value: k, label: text.en.names[k] }));
	const extremeOptions = $derived([
		{ value: 'with' as const, label: L.with },
		{ value: 'without' as const, label: L.without }
	]);
	const qOptions = $derived([
		{ value: 'uniform' as const, label: L.uniform },
		{ value: 'normal' as const, label: L.normal }
	]);
	const pOptions = [
		{ value: 'yeo-johnson' as const, label: 'Yeo–Johnson' },
		{ value: 'box-cox' as const, label: 'Box–Cox' }
	];

	function reset() {
		kind = 'standard';
		extremes = 'with';
		qOutput = 'uniform';
		pMethod = 'yeo-johnson';
		logProbe = 2;
	}

	const legend = $derived([
		{ label: L.legIn, color: 'var(--series-1)', kind: 'swatch' as const },
		{ label: L.legCurve, color: 'var(--series-2)' },
		{ label: L.legOut, color: 'var(--series-2)', kind: 'swatch' as const, opacity: 0.55 },
		{ label: L.legProbe, color: 'var(--ink)', dashed: true },
		...(target ? [{ label: L.legTarget, color: 'var(--ink-2)' }] : [])
	]);
	const uid = $props.id();
	const clipId = `scaler-plot-${uid}`;

	// Layout of the transfer chart: curve top-left, input histogram below, output histogram right
	const STRIP = 64;
	const GAP = 8;
	const ROW = 46;
	const jitter = (i: number) => (((i * 0.6180339887) % 1) - 0.5) * 0.55;
	const bulkWidth = $derived(percentile(Z, 75) - percentile(Z, 25));
</script>

<div class="panel sim">
	<div class="controls">
		<div class="field wide">
			<span class="label">{L.scaler}</span>
			<SegmentedControl label={L.scaler} options={kindOptions} bind:value={kind} />
		</div>
		{#if kind === 'quantile'}
			<div class="field">
				<span class="label">{L.qOutput}</span>
				<SegmentedControl label={L.qOutput} options={qOptions} bind:value={qOutput} />
			</div>
		{:else if kind === 'power'}
			<div class="field">
				<span class="label">{L.pMethod}</span>
				<SegmentedControl label={L.pMethod} options={pOptions} bind:value={pMethod} />
			</div>
		{/if}
		<div class="field">
			<span class="label">{L.extremes}</span>
			<SegmentedControl label={L.extremes} options={extremeOptions} bind:value={extremes} />
		</div>
		<Slider
			label={L.probe}
			bind:value={logProbe}
			min={Math.log10(PROBE_MIN)}
			max={Math.log10(xMax - 20)}
			step={0.005}
			format={() => `${fmt(lang, probe, 0)} ${lang === 'de' ? 'Tsd. €' : 'k€'}`}
		/>
		<div class="buttons"><Button onclick={reset}>{t(lang, 'controls.reset')}</Button></div>
	</div>

	<div class="main">
		<div class="plot">
			<Chart label={L.chart} height={400} margin={{ top: 10, right: 8, bottom: 40, left: 52 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const mainW = Math.max(0, innerWidth - STRIP - GAP)}
					{@const mainH = Math.max(0, innerHeight - STRIP - GAP)}
					{@const x = scaleLinear().domain(xDomain).range([0, mainW])}
					{@const y = scaleLinear().domain(yDomain).range([mainH, 0])}
					{@const inMax = Math.max(...inBins.map((b) => b.count))}
					{@const outMax = Math.max(...outBins.map((b) => b.count), ...targetCurve.map((p) => p.c))}
					{@const hIn = scaleLinear().domain([0, inMax]).range([STRIP, 0])}
					{@const wOut = scaleLinear()
						.domain([0, target ? outMax * 1.15 : outMax])
						.range([0, STRIP])}
					{@const pz = model.transform(probe)}
					<AxisY scale={y} innerWidth={mainW} ticks={6} grid label={L.outAxis} format={fTick} />
					<clipPath id={clipId}><rect x="0" y="-4" width={mainW + 4} height={mainH + 8} /></clipPath
					>
					<g clip-path="url(#{clipId})">
						<Line points={curve} xScale={x} yScale={y} color="var(--series-2)" width={2.5} />
					</g>
					{#each data as v, i (i)}
						<circle
							class="pt"
							class:ext={isExtreme(i)}
							cx={x(v)}
							cy={y(Z[i])}
							r={isExtreme(i) ? 4 : 2.8}
						/>
					{/each}
					<!-- the followed income -->
					<!-- below the plotted range (power curve under the smallest income): stop at the edge, arrow down -->
					{@const below = pz < yDomain[0]}
					<line
						class="probe"
						x1={x(probe)}
						x2={x(probe)}
						y1={mainH + GAP + STRIP}
						y2={below ? mainH : y(pz)}
					/>
					{#if !below}
						<line class="probe" x1={0} x2={innerWidth} y1={y(pz)} y2={y(pz)} />
						<circle class="probe-dot" cx={x(probe)} cy={y(pz)} r="5" />
					{/if}
					<text
						class="probe-label"
						x={Math.min(x(probe) + 6, mainW - 4)}
						y={below ? mainH - 6 : Math.max(y(pz) - 8, 12)}
						text-anchor={x(probe) + 6 > mainW - 60 ? 'end' : 'start'}
						>{f2(pz)}{below ? ' ↓' : ''}</text
					>
					<!-- input histogram under the curve -->
					<g transform="translate(0,{mainH + GAP})">
						{#each inBins as b (b.x0)}
							{#if b.count > 0}
								<rect
									class="hin"
									x={x(b.x0) + 0.5}
									width={Math.max(0.5, x(b.x1) - x(b.x0) - 1)}
									y={hIn(b.count)}
									height={STRIP - hIn(b.count)}
								/>
							{/if}
						{/each}
						<AxisX scale={x} innerHeight={STRIP} ticks={6} label={L.inAxis} />
					</g>
					<!-- output histogram right of the curve -->
					<g transform="translate({mainW + GAP},0)">
						<line class="base" x1="0" x2="0" y1="0" y2={mainH} />
						{#each outBins as b (b.x0)}
							{#if b.count > 0}
								<rect
									class="hout"
									x="0"
									width={wOut(b.count)}
									y={y(b.x1) + 0.5}
									height={Math.max(0.5, y(b.x0) - y(b.x1) - 1)}
								/>
							{/if}
						{/each}
						{#if targetCurve.length}
							<path
								class="target"
								d={'M' + targetCurve.map((p) => `${wOut(p.c)},${y(p.v)}`).join('L')}
							/>
						{/if}
					</g>
				{/snippet}
			</Chart>
			<Legend items={legend} />
		</div>

		<div class="readout">
			<p class="label">{L.names[kind]}</p>
			<Formula tex={formula} />
			<p class="note tabular">
				{fill(L.fitted, { n: data.length })}: {params}
			</p>
			<p class="eq tabular">
				{fill(L.probeOut, { x: fmt(lang, probe, 0), z: f2(model.transform(probe)) })}
			</p>
			<div>
				<p class="label">{L.out}</p>
				<table class="tabular">
					<tbody>
						<tr>
							<th scope="row">{L.min} / {L.median} / {L.max}</th>
							<td>{f2(stats.min)} / {f2(stats.median)} / {f2(stats.max)}</td>
						</tr>
						<tr>
							<th scope="row">{L.mean} / {L.sd}</th>
							<td>{f2(stats.mean)} / {f2(stats.sd)}</td>
						</tr>
						<tr>
							<th scope="row">{L.iqr}</th>
							<td>{f2(stats.iqr)}</td>
						</tr>
					</tbody>
				</table>
			</div>
			<p class="note tabular">
				{fill(L.bulk, { w: f2(bulkWidth), range: f2(stats.max - stats.min) })}
			</p>
			{#if extremes === 'with'}
				<p class="note tabular">
					{fill(L.extremesLand, {
						list: EXTREME_INCOMES.map((v) => f2(model.transform(v))).join(', ')
					})}
				</p>
			{/if}
		</div>
	</div>

	<div class="compare">
		<p class="label">{L.allTitle}</p>
		<Chart
			label={L.all}
			height={ROW * KINDS.length + 10}
			margin={{ top: 4, right: 16, bottom: 6, left: 150 }}
		>
			{#snippet children({ innerWidth })}
				{#each KINDS as k, r (k)}
					{@const m = all[r]}
					{@const zs = data.map(m.transform)}
					{@const lo = Math.min(...zs, m.transform(probe))}
					{@const hi = Math.max(...zs, m.transform(probe))}
					{@const sx = scaleLinear().domain([lo, hi]).nice(4).range([0, innerWidth])}
					{@const top = r * ROW}
					<g transform="translate(0,{top})" class:active={k === kind}>
						<text class="rowname" x={-12} y={ROW / 2 - 6} text-anchor="end">{L.names[k]}</text>
						<line class="rowbase" x1="0" x2={innerWidth} y1={ROW - 18} y2={ROW - 18} />
						{#each sx.ticks(5) as tv (tv)}
							<line class="rowtick" x1={sx(tv)} x2={sx(tv)} y1={ROW - 18} y2={ROW - 14} />
							<text class="rowticklabel" x={sx(tv)} y={ROW - 4} text-anchor="middle"
								>{fmt(lang, tv, Math.abs(tv) < 10 && tv % 1 !== 0 ? 1 : 0)}</text
							>
						{/each}
						<line
							class="rowprobe"
							x1={sx(m.transform(probe))}
							x2={sx(m.transform(probe))}
							y1="2"
							y2={ROW - 18}
						/>
						{#each zs as z, i (i)}
							<circle
								class="rowpt"
								class:ext={isExtreme(i)}
								cx={sx(z)}
								cy={(ROW - 20) / 2 + jitter(i) * (ROW - 22)}
								r={isExtreme(i) ? 3.6 : 2.6}
							/>
						{/each}
					</g>
				{/each}
			{/snippet}
		</Chart>
		<p class="note">{L.rowNote}</p>
	</div>
</div>

<PythonPanel
	label={lang === 'de' ? 'Python-Code: Skalierer im Vergleich' : 'Python code: scalers compared'}
	code={scalerPython({
		income: data,
		probe,
		qOutput,
		pMethod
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
		grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.field.wide {
		grid-column: 1 / -1;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
		margin: 0;
	}
	.buttons {
		display: flex;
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
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 0.8;
	}
	.pt.ext,
	.rowpt.ext {
		fill: var(--surface);
		stroke: var(--series-1);
		stroke-width: 1.8;
	}
	.hin {
		fill: var(--series-1);
	}
	.hout {
		fill: var(--series-2);
		opacity: 0.55;
	}
	.base,
	.rowbase {
		stroke: var(--border);
	}
	.target {
		fill: none;
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.probe {
		stroke: var(--ink);
		stroke-width: 1.2;
		stroke-dasharray: 4 3;
	}
	.probe-dot {
		fill: var(--ink);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.probe-label {
		font-size: 12px;
		font-weight: 700;
		fill: var(--ink);
		paint-order: stroke;
		stroke: var(--surface);
		stroke-width: 3px;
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
		margin: 0;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	th,
	td {
		padding: 0.2rem 0.3rem;
		text-align: right;
		border-bottom: 1px solid var(--border);
	}
	th[scope='row'] {
		text-align: left;
		font-weight: 500;
		color: var(--ink-2);
	}
	.compare {
		display: grid;
		gap: 0.3rem;
	}
	.rowname {
		font-size: 12.5px;
		fill: var(--ink-2);
	}
	.active .rowname {
		fill: var(--ink);
		font-weight: 700;
	}
	.rowtick {
		stroke: var(--border);
	}
	.rowticklabel {
		font-size: 10.5px;
		fill: var(--ink-2);
	}
	.rowpt {
		fill: var(--series-1);
		opacity: 0.8;
	}
	.active .rowpt:not(.ext) {
		fill: var(--series-2);
		opacity: 1;
	}
	.rowprobe {
		stroke: var(--ink);
		stroke-width: 1.5;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
