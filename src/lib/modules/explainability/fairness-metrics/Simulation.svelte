<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { loanApplications } from '#lib/data/applications.ts';
	import { boostPredict, fitBoosting } from '#lib/ml/ensemble.ts';
	import {
		decide,
		equalizeThresholds,
		minimaxThresholds,
		groupRates,
		type FairnessCriterion,
		type GroupRates,
		type ThresholdChoice
	} from '#lib/ml/explain.ts';
	import { LOAN_MODEL, loanModel } from '../model.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';

	const START = 0.5;
	const FAIR = 0.05;
	const GAUGE = 0.3;
	const DOT_R = 3.4;
	const CRITERIA: FairnessCriterion[] = ['selectionRate', 'tpr', 'precision'];
	const DISTRICT_COLUMN = 4;
	const MIN_ACCURACY = 0.7;

	const text = {
		en: {
			splitLabel: 'Thresholds',
			one: 'one for everyone',
			two: 'one per group',
			thrOne: 'Threshold',
			thrA: 'Threshold, group A',
			thrB: 'Threshold, group B',
			hint: 'Drag a line (or focus it and use the arrow keys). Applicants to the right of it are approved.',
			handle: 'Threshold for {g}: approve from a probability of {v}',
			chart:
				'Two dot strips, group A above and group B below. Every dot is a test application at its predicted probability of repayment; repaid applications stack upwards from the baseline, defaulted ones downwards. A draggable threshold line per group: applicants to its right are approved.',
			groupA: 'Group A',
			groupB: 'Group B',
			xAxis: 'Predicted probability of repayment',
			repaid: 'repaid',
			defaulted: 'defaulted',
			legRepaid: 'repaid',
			legDefaulted: 'defaulted',
			legYours: 'your threshold',
			legAlg: 'algorithm',
			legApproved: 'approved',
			tableCaption: 'Rates per group and the gaps between them',
			rate: 'Rate',
			gap: 'Gap (B − A)',
			base: 'Base rate (share who repay)',
			sel: 'Approval rate',
			selDef: 'demographic parity',
			tpr: 'True positive rate',
			tprDef: 'equal opportunity',
			prec: 'Precision',
			precDef: 'predictive parity',
			fpr: 'False positive rate',
			n: 'applications',
			selShort: 'approval rate',
			acc: 'Accuracy',
			fair: 'within 5 pp',
			unfair: 'above 5 pp',
			na: 'nobody approved',
			maxGap: 'Largest of the three gaps',
			algTitle: 'The algorithm equalises one criterion at a time',
			algIntro:
				'For each criterion it tries every pair of thresholds from 0.05 to 0.95 and keeps the most accurate pair whose gap is within 5 pp, or the pair with the smallest gap if none gets there. The last row searches all pairs for the smallest largest gap over all three criteria among pairs with accuracy of at least 70 %. Pick a row to see it in the strips above.',
			equalise: 'Show the result for',
			rowYours: 'Your thresholds',
			rowMinimax: 'Smallest largest gap (accuracy ≥ 70 %)',
			rowSel: 'Approval rate',
			rowTpr: 'True positive rate',
			rowPrec: 'Precision',
			thresholds: 'Thresholds A / B',
			bestBar: 'Smallest possible (accuracy ≥ 70 %)',
			algNote:
				'Each search closes its own gap and leaves the other two open. Equal precision is bought with very different bars: group A is approved at almost every probability, group B only from about two in three, so the approval-rate gap grows to 48 pp. The last row is the scoreboard bar: no pair of thresholds with accuracy of at least 70 % has a largest gap below 13.3 pp.',
			proxyTitle: 'The model never sees the group, so where does the gap come from?',
			proxyIntro:
				'The group is not a feature, but district and income carry much of it. Share of group B per district, over all 360 applications:',
			district: 'District {d}',
			shareB: '{s} of {n} applications are group B',
			unaware: 'Model',
			withD: 'with district',
			withoutD: 'without district',
			proxyNote:
				'Refitted with the same settings on the columns without district, single threshold 0.5. Income, which really drives repayment, also differs between the groups, so the gap shrinks but does not close.',
			proxyA: 'Approval rate, group A',
			proxyB: 'Approval rate, group B',
			proxyGap: 'Gap (B − A)',
			proxyAcc: 'Accuracy',
			proxyChart: 'Share of group B per district',
			pp: 'pp'
		},
		de: {
			splitLabel: 'Schwellenwerte',
			one: 'einer für alle',
			two: 'einer pro Gruppe',
			thrOne: 'Schwellenwert',
			thrA: 'Schwellenwert, Gruppe A',
			thrB: 'Schwellenwert, Gruppe B',
			hint: 'Zieh eine Linie (oder fokussiere sie und nimm die Pfeiltasten). Antragsteller rechts davon werden angenommen.',
			handle: 'Schwellenwert für {g}: Zusage ab einer Wahrscheinlichkeit von {v}',
			chart:
				'Zwei Punktstreifen, Gruppe A oben und Gruppe B unten. Jeder Punkt ist ein Test-Antrag bei seiner vorhergesagten Rückzahlwahrscheinlichkeit; zurückgezahlte Anträge stapeln sich nach oben von der Grundlinie, ausgefallene nach unten. Pro Gruppe eine verschiebbare Schwellenlinie: Antragsteller rechts davon werden angenommen.',
			groupA: 'Gruppe A',
			groupB: 'Gruppe B',
			xAxis: 'Vorhergesagte Rückzahlwahrscheinlichkeit',
			repaid: 'zurückgezahlt',
			defaulted: 'ausgefallen',
			legRepaid: 'zurückgezahlt',
			legDefaulted: 'ausgefallen',
			legYours: 'dein Schwellenwert',
			legAlg: 'Algorithmus',
			legApproved: 'angenommen',
			tableCaption: 'Raten pro Gruppe und die Lücken dazwischen',
			rate: 'Rate',
			gap: 'Lücke (B − A)',
			base: 'Basisrate (Anteil, der zurückzahlt)',
			sel: 'Zusagequote',
			selDef: 'Demographic Parity',
			tpr: 'Richtig-positiv-Rate',
			tprDef: 'Equal Opportunity',
			prec: 'Präzision',
			precDef: 'Predictive Parity',
			fpr: 'Falsch-positiv-Rate',
			n: 'Anträge',
			selShort: 'Zusagequote',
			acc: 'Genauigkeit',
			fair: 'innerhalb 5 PP',
			unfair: 'über 5 PP',
			na: 'niemand angenommen',
			maxGap: 'Größte der drei Lücken',
			algTitle: 'Der Algorithmus gleicht ein Kriterium nach dem anderen aus',
			algIntro:
				'Für jedes Kriterium probiert er alle Schwellenwert-Paare von 0,05 bis 0,95 und behält das genaueste Paar, dessen Lücke innerhalb von 5 PP liegt, oder das Paar mit der kleinsten Lücke, falls keins so weit kommt. Die letzte Zeile sucht unter allen Paaren mit mindestens 70 % Genauigkeit die kleinste Größtlücke über alle drei Kriterien. Wähle eine Zeile, um sie oben in den Streifen zu sehen.',
			equalise: 'Ergebnis zeigen für',
			rowYours: 'Deine Schwellenwerte',
			rowMinimax: 'Kleinste Größtlücke (Genauigkeit ≥ 70 %)',
			rowSel: 'Zusagequote',
			rowTpr: 'Richtig-positiv-Rate',
			rowPrec: 'Präzision',
			thresholds: 'Schwellenwerte A / B',
			bestBar: 'Kleinstmöglich (Genauigkeit ≥ 70 %)',
			algNote:
				'Jede Suche schließt ihre eigene Lücke und lässt die beiden anderen offen. Gleiche Präzision kostet sehr verschiedene Hürden: Gruppe A wird bei fast jeder Wahrscheinlichkeit angenommen, Gruppe B erst ab etwa zwei von drei, die Zusagelücke wächst daher auf 48 PP. Die letzte Zeile ist der Balken des Scoreboards: Kein Paar mit mindestens 70 % Genauigkeit hat eine Größtlücke unter 13,3 PP.',
			proxyTitle: 'Das Modell sieht die Gruppe nie, woher kommt die Lücke?',
			proxyIntro:
				'Die Gruppe ist kein Merkmal, aber Bezirk und Einkommen tragen viel davon. Anteil der Gruppe B pro Bezirk, über alle 360 Anträge:',
			district: 'Bezirk {d}',
			shareB: '{s} von {n} Anträgen sind Gruppe B',
			unaware: 'Modell',
			withD: 'mit Bezirk',
			withoutD: 'ohne Bezirk',
			proxyNote:
				'Mit denselben Einstellungen ohne die Spalte Bezirk neu angepasst, ein Schwellenwert von 0,5. Das Einkommen, das die Rückzahlung tatsächlich treibt, unterscheidet sich ebenfalls zwischen den Gruppen, die Lücke schrumpft also, schließt sich aber nicht.',
			proxyA: 'Zusagequote, Gruppe A',
			proxyB: 'Zusagequote, Gruppe B',
			proxyGap: 'Lücke (B − A)',
			proxyAcc: 'Genauigkeit',
			proxyChart: 'Anteil der Gruppe B pro Bezirk',
			pp: 'PP'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const m = loanModel();
	const proba = m.proba(m.Xtest);
	const y = m.ytest;
	const grp = m.test.map((a) => a.group);
	const n = proba.length;

	const accuracyOf = (pred: number[]) => pred.filter((v, i) => v === y[i]).length / n;
	/** Gaps B − A of approval rate, TPR and precision (NaN when undefined). */
	const gapsOf = (r: GroupRates[]) => CRITERIA.map((c) => r[1][c] - r[0][c]);
	/** Largest |gap|; an undefined gap counts as 1. */
	const maxOf = (gaps: number[]) =>
		Math.max(...gaps.map((g) => (Number.isNaN(g) ? 1 : Math.abs(g))));

	function summarise(thresholds: number[]) {
		const pred = decide(proba, grp, thresholds);
		const rates = groupRates(y, pred, grp);
		const gaps = gapsOf(rates);
		return { thresholds, pred, rates, gaps, acc: accuracyOf(pred), maxGap: maxOf(gaps) };
	}

	let mode = $state<'manual' | 'model'>('manual');
	let split = $state<'one' | 'two'>('one');
	let t0 = $state(START);
	let tA = $state(START);
	let tB = $state(START);
	let crit = $state<FairnessCriterion | 'minimax'>('selectionRate');
	let proxy = $state<'with' | 'without'>('with');

	const yoursTh = $derived(split === 'one' ? [t0, t0] : [tA, tB]);
	const yours = $derived(summarise(yoursTh));

	/** The three searches take a moment; run them the first time the algorithm is asked. */
	let algoCache: ThresholdChoice[] | undefined;
	const algo = $derived.by(() => {
		if (mode !== 'model') return undefined;
		algoCache ??= [
			...CRITERIA.map((c) => equalizeThresholds(proba, y, grp, c)),
			minimaxThresholds(proba, y, grp, { minAccuracy: MIN_ACCURACY })!
		];
		return algoCache.map((c) => ({ ...c, ...summarise(c.thresholds) }));
	});
	const ROWS = [...CRITERIA, 'minimax'] as const;
	const algoChosen = $derived(algo?.[ROWS.indexOf(crit)]);
	const shown = $derived(algoChosen ?? yours);
	const bestMax = $derived(algo ? algo[3].maxGap : 0);

	const shownLines = $derived(shown.thresholds);
	const showYoursDashed = $derived(mode === 'model');

	function reset() {
		split = 'one';
		t0 = tA = tB = START;
	}

	const round2 = (v: number) => Math.min(1, Math.max(0, Math.round(v * 100) / 100));
	function setT(k: number, v: number) {
		const r = round2(v);
		if (split === 'one') t0 = r;
		else if (k === 0) tA = r;
		else tB = r;
	}

	// Handles: pointer, touch and keyboard
	let area = $state<SVGRectElement>();
	let dragging = $state<number | null>(null);
	function onKey(e: KeyboardEvent, k: number) {
		const step = e.shiftKey ? 0.1 : 0.01;
		const cur = yoursTh[k];
		if (e.key === 'ArrowRight' || e.key === 'ArrowUp') setT(k, cur + step);
		else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') setT(k, cur - step);
		else if (e.key === 'Home') setT(k, 0);
		else if (e.key === 'End') setT(k, 1);
		else return;
		e.preventDefault();
	}

	/** Deterministic dot-plot stacking: each dot goes into the lowest row with room. */
	function stack(idx: number[], sx: (v: number) => number): number[] {
		const order = idx
			.map((i) => ({ i, px: sx(proba[i]) }))
			.sort((a, b) => a.px - b.px || a.i - b.i);
		const lastInRow: number[] = [];
		const rows = new Array<number>(n).fill(0);
		for (const { i, px } of order) {
			let r = 0;
			while (lastInRow[r] !== undefined && px - lastInRow[r] < DOT_R * 2 + 0.4) r++;
			lastInRow[r] = px;
			rows[i] = r;
		}
		return rows;
	}
	const sets = [0, 1].map((k) => ({
		repaid: proba.flatMap((_, i) => (grp[i] === k && y[i] === 1 ? [i] : [])),
		defaulted: proba.flatMap((_, i) => (grp[i] === k && y[i] === 0 ? [i] : []))
	}));

	const f2 = (v: number) => fmt(lang, v, 2);
	const pct = (v: number) => (Number.isFinite(v) ? `${fmt(lang, v * 100, 0)} %` : '–');
	const pctPlain = (v: number) => (Number.isFinite(v) ? `${fmt(lang, v * 100, 1)} %` : '–');
	/** Signed percentage points with a real minus sign. */
	const pp = (v: number) =>
		Number.isFinite(v)
			? `${v > 0.0005 ? '+' : v < -0.0005 ? '−' : ''}${fmt(lang, Math.abs(v) * 100, 1)} ${L.pp}`
			: '–';
	/** Unsigned percentage points. */
	const ppAbs = (v: number) => `${fmt(lang, v * 100, 1)} ${L.pp}`;
	const isFair = (g: number) => Number.isFinite(g) && Math.abs(g) <= FAIR + 1e-9;

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const splitOptions = $derived([
		{ value: 'one' as const, label: L.one },
		{ value: 'two' as const, label: L.two }
	]);
	const critOptions = $derived([
		{ value: 'selectionRate' as const, label: L.rowSel },
		{ value: 'tpr' as const, label: L.rowTpr },
		{ value: 'precision' as const, label: L.rowPrec },
		{ value: 'minimax' as const, label: L.rowMinimax }
	]);
	const proxyOptions = $derived([
		{ value: 'with' as const, label: L.withD },
		{ value: 'without' as const, label: L.withoutD }
	]);
	const legendItems = $derived([
		{ label: L.legRepaid, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legDefaulted, color: 'var(--critical)', kind: 'dot' as const },
		{
			label: mode === 'model' ? L.legAlg : L.legYours,
			color: mode === 'model' ? 'var(--series-2)' : 'var(--series-3)'
		},
		...(showYoursDashed ? [{ label: L.legYours, color: 'var(--series-3)', dashed: true }] : [])
	]);

	const rows = $derived([
		{ key: 'sel', name: L.sel, def: L.selDef, k: 'selectionRate' as const, gauge: true },
		{ key: 'tpr', name: L.tpr, def: L.tprDef, k: 'tpr' as const, gauge: true },
		{ key: 'prec', name: L.prec, def: L.precDef, k: 'precision' as const, gauge: true },
		{ key: 'base', name: L.base, def: '', k: 'baseRate' as const, gauge: false },
		{ key: 'fpr', name: L.fpr, def: '', k: 'fpr' as const, gauge: false }
	]);

	// Proxy section
	const everyone = loanApplications();
	const districts = [1, 2, 3, 4].map((d) => {
		const a = everyone.filter((x) => x.district === d);
		const b = a.filter((x) => x.group === 1).length;
		return { d, n: a.length, b, share: b / a.length };
	});
	let noDistrictCache: number[] | undefined;
	function noDistrictProba(): number[] {
		if (!noDistrictCache) {
			const drop = (X: number[][]) => X.map((r) => r.filter((_, j) => j !== DISTRICT_COLUMN));
			const booster = fitBoosting(drop(m.Xtrain), m.ytrain, { loss: 'log_loss', ...LOAN_MODEL });
			noDistrictCache = drop(m.Xtest).map((r) => boostPredict(booster, r));
		}
		return noDistrictCache;
	}
	const proxyStats = $derived.by(() => {
		const pr = proxy === 'with' ? proba : noDistrictProba();
		const pred = decide(pr, grp, [0.5, 0.5]);
		const r = groupRates(y, pred, grp);
		return { a: r[0].selectionRate, b: r[1].selectionRate, acc: accuracyOf(pred) };
	});
</script>

<div class="panel sim">
	<div class="fields">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<div class="field">
			<span class="label">{L.splitLabel}</span>
			<SegmentedControl label={L.splitLabel} options={splitOptions} bind:value={split} />
		</div>
	</div>

	<div class="controls">
		{#if split === 'one'}
			<Slider label={L.thrOne} bind:value={t0} min={0} max={1} step={0.01} format={f2} />
		{:else}
			<Slider label={L.thrA} bind:value={tA} min={0} max={1} step={0.01} format={f2} />
			<Slider label={L.thrB} bind:value={tB} min={0} max={1} step={0.01} format={f2} />
		{/if}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	</div>

	<div class="plot">
		<Chart label={L.chart} height={350} margin={{ top: 6, right: 16, bottom: 44, left: 16 }}>
			{#snippet children({ innerWidth, innerHeight })}
				{@const x = scaleLinear().domain([0, 1]).range([0, innerWidth])}
				{@const band = innerHeight / 2}
				{@const half = (band - 22) / 2}
				<rect
					bind:this={area}
					width={innerWidth}
					height={innerHeight}
					fill="transparent"
					role="presentation"
				/>
				<AxisX scale={x} {innerHeight} ticks={10} format={f2} label={L.xAxis} />
				{#each [0, 1] as k (k)}
					{@const top = k * band}
					{@const base = top + 20 + half}
					{@const up = stack(sets[k].repaid, x)}
					{@const down = stack(sets[k].defaulted, x)}
					{@const maxRow =
						Math.max(
							1,
							...sets[k].repaid.map((i) => up[i]),
							...sets[k].defaulted.map((i) => down[i])
						) + 1}
					{@const rowH = Math.min(DOT_R * 2 + 0.6, (half - 4) / maxRow)}
					{@const lineX = x(Math.min(shownLines[k], 1))}
					{@const r = shown.rates[k]}
					<rect
						class="flag"
						x={lineX}
						y={top + 16}
						width={Math.max(0, innerWidth - lineX)}
						height={band - 18}
					/>
					<text class="band" x="0" y={top + 12}>
						{k === 0 ? L.groupA : L.groupB}
						<tspan class="sub">· {r.n} {L.n}, {L.selShort} {pct(r.selectionRate)}</tspan>
					</text>
					<line class="sep" x1="0" x2={innerWidth} y1={base} y2={base} />
					{#each sets[k].repaid as i (i)}
						<circle
							class="pt"
							cx={x(proba[i])}
							cy={base - DOT_R - 1 - up[i] * rowH}
							r={DOT_R}
							fill="var(--series-1)"
						/>
					{/each}
					{#each sets[k].defaulted as i (i)}
						<circle
							class="pt"
							cx={x(proba[i])}
							cy={base + DOT_R + 1 + down[i] * rowH}
							r={DOT_R}
							fill="var(--critical)"
						/>
					{/each}
					{#if showYoursDashed}
						<line
							class="tline"
							x1={x(yoursTh[k])}
							x2={x(yoursTh[k])}
							y1={top + 16}
							y2={top + band - 2}
							stroke="var(--series-3)"
							stroke-dasharray="5 4"
						/>
					{/if}
					<line
						class="tline"
						x1={lineX}
						x2={lineX}
						y1={top + 16}
						y2={top + band - 2}
						stroke={mode === 'model' ? 'var(--series-2)' : 'var(--series-3)'}
						stroke-width="2.5"
					/>
					{#if mode === 'manual'}
						<g
							class="handle"
							class:dragging={dragging === k}
							role="slider"
							tabindex="0"
							aria-valuemin="0"
							aria-valuemax="1"
							aria-valuenow={yoursTh[k]}
							aria-valuetext={fill(L.handle, {
								g: k === 0 ? L.groupA : L.groupB,
								v: f2(yoursTh[k])
							})}
							aria-label={fill(L.handle, { g: k === 0 ? L.groupA : L.groupB, v: f2(yoursTh[k]) })}
							onkeydown={(e) => onKey(e, k)}
							onpointerdown={(e) => {
								(e.currentTarget as SVGGElement).setPointerCapture(e.pointerId);
								dragging = k;
							}}
							onpointermove={(e) => {
								if (dragging === k) {
									const box = area!.getBoundingClientRect();
									setT(k, x.invert(((e.clientX - box.left) / box.width) * innerWidth));
								}
							}}
							onpointerup={() => (dragging = null)}
							onpointercancel={() => (dragging = null)}
						>
							<rect class="hit" x={lineX - 12} y={top + 16} width="24" height={band - 18} />
							<rect class="knob" x={lineX - 6} y={base - 11} width="12" height="22" rx="4" />
						</g>
					{/if}
				{/each}
			{/snippet}
		</Chart>
		{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
		<Legend items={legendItems} />
	</div>

	<table class="rates tabular">
		<caption>{L.tableCaption}</caption>
		<thead>
			<tr>
				<th scope="col">{L.rate}</th>
				<th scope="col" class="num">{L.groupA}</th>
				<th scope="col" class="num">{L.groupB}</th>
				<th scope="col">{L.gap}</th>
			</tr>
		</thead>
		<tbody>
			{#each rows as row (row.key)}
				{@const a = shown.rates[0][row.k]}
				{@const b = shown.rates[1][row.k]}
				{@const gap = b - a}
				<tr class:crit={row.gauge}>
					<th scope="row">
						{row.name}{#if row.def}<span class="def">({row.def})</span>{/if}
					</th>
					<td class="num">{pct(a)}</td>
					<td class="num">{pct(b)}</td>
					<td
						><div class="gapcell">
							{#if row.gauge}
								<svg class="gauge" viewBox="0 0 120 16" aria-hidden="true" focusable="false">
									<rect
										class="ok"
										x={60 - (FAIR / GAUGE) * 60}
										width={(FAIR / GAUGE) * 120}
										height="16"
									/>
									<line class="zero" x1="60" x2="60" y1="0" y2="16" />
									{#if Number.isFinite(gap)}
										<circle
											class="mark"
											class:good={isFair(gap)}
											cx={60 + Math.max(-1, Math.min(1, gap / GAUGE)) * 56}
											cy="8"
											r="5"
										/>
									{/if}
								</svg>
								<span class="gv">{pp(gap)}</span>
								<span class="chk" class:good={isFair(gap)}>
									{#if isFair(gap)}✓ {L.fair}{:else if Number.isNaN(gap)}{L.na}{:else}{L.unfair}{/if}
								</span>
							{:else}
								<span class="gv muted">{pp(gap)}</span>
							{/if}
						</div></td
					>
				</tr>
			{/each}
		</tbody>
	</table>
	<p class="note tabular">
		{L.acc}: <strong>{pctPlain(shown.acc)}</strong> · {L.maxGap}:
		<strong>{ppAbs(shown.maxGap)}</strong>
	</p>

	{#if mode === 'model' && algo}
		<h3>{L.algTitle}</h3>
		<p class="note">{L.algIntro}</p>
		<div class="field">
			<span class="label">{L.equalise}</span>
			<SegmentedControl label={L.equalise} options={critOptions} bind:value={crit} />
		</div>
		<div class="scroll">
			<table class="alg tabular">
				<caption class="sr">{L.algTitle}</caption>
				<thead>
					<tr>
						<th scope="col">{L.equalise}</th>
						<th scope="col" class="num">{L.thresholds}</th>
						<th scope="col" class="num">{L.sel}</th>
						<th scope="col" class="num">{L.tpr}</th>
						<th scope="col" class="num">{L.prec}</th>
						<th scope="col" class="num">{L.acc}</th>
					</tr>
				</thead>
				<tbody>
					{#each [{ key: 'yours', name: L.rowYours, s: yours }, ...algo.map( (a, i) => ({ key: ROWS[i], name: critOptions[i].label, s: a }) )] as row (row.key)}
						<tr class:sel={row.key === crit}>
							<th scope="row">{row.name}</th>
							<td class="num">{f2(row.s.thresholds[0])} / {f2(row.s.thresholds[1])}</td>
							{#each row.s.gaps as g, j (j)}
								<td class="num" class:eq={row.key === CRITERIA[j]}>
									<span class:good={isFair(g)}>{pp(g)}{isFair(g) ? '\u00a0✓' : ''}</span>
								</td>
							{/each}
							<td class="num">{pctPlain(row.s.acc)}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		<p class="note">{L.algNote}</p>
		<Scoreboard
			metric={L.maxGap}
			yours={yours.maxGap}
			best={bestMax}
			bestLabel={L.bestBar}
			format={ppAbs}
			tolerance={0}
		/>
	{/if}
</div>

<div class="panel sim">
	<h3>{L.proxyTitle}</h3>
	<p class="note">{L.proxyIntro}</p>
	<ul class="bars" aria-label={L.proxyChart}>
		{#each districts as d (d.d)}
			<li>
				<span class="dl">{fill(L.district, { d: d.d })}</span>
				<span class="bar"><span class="fillbar" style:width="{d.share * 100}%"></span></span>
				<span class="dv tabular">{pct(d.share)}</span>
				<span class="dn">{fill(L.shareB, { s: d.b, n: d.n })}</span>
			</li>
		{/each}
	</ul>
	<div class="field">
		<span class="label">{L.unaware}</span>
		<SegmentedControl label={L.unaware} options={proxyOptions} bind:value={proxy} />
	</div>
	<dl class="facts tabular">
		<div>
			<dt>{L.proxyA}</dt>
			<dd>{pctPlain(proxyStats.a)}</dd>
		</div>
		<div>
			<dt>{L.proxyB}</dt>
			<dd>{pctPlain(proxyStats.b)}</dd>
		</div>
		<div class="goal">
			<dt>{L.proxyGap}</dt>
			<dd>{pp(proxyStats.b - proxyStats.a)}</dd>
		</div>
		<div>
			<dt>{L.proxyAcc}</dt>
			<dd>{pctPlain(proxyStats.acc)}</dd>
		</div>
	</dl>
	<p class="note">{L.proxyNote}</p>
</div>

<PythonPanel code={python({ thresholds: [yoursTh[0], yoursTh[1]] })} />

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.fields {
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
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.buttons {
		display: flex;
		gap: 0.4rem;
	}
	.plot {
		min-width: 0;
	}
	.hint {
		margin: 0.25rem 0 0.5rem;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.flag {
		fill: var(--series-3);
		opacity: 0.1;
		pointer-events: none;
	}
	.sep {
		stroke: var(--axis);
		stroke-width: 1;
	}
	.band {
		font-size: 13px;
		font-weight: 700;
		fill: var(--ink);
	}
	.band .sub {
		font-weight: 400;
		fill: var(--ink-2);
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 0.8;
		pointer-events: none;
	}
	.tline {
		pointer-events: none;
	}
	.handle {
		cursor: ew-resize;
		touch-action: none;
	}
	.handle:focus {
		outline: none;
	}
	.hit {
		fill: transparent;
	}
	.knob {
		fill: var(--series-3);
		stroke: var(--surface);
		stroke-width: 2;
	}
	.handle:hover .knob,
	.handle:focus-visible .knob,
	.handle.dragging .knob {
		stroke: var(--ink);
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.88rem;
	}
	caption {
		text-align: left;
		font-weight: 600;
		padding-bottom: 0.3rem;
	}
	.sr {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
	}
	th,
	td {
		padding: 0.3rem 0.5rem;
		border-bottom: 1px solid var(--axis);
		text-align: left;
		vertical-align: middle;
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
	}
	.num {
		text-align: right;
		white-space: nowrap;
	}
	.def {
		display: block;
		font-size: 0.78rem;
		color: var(--ink-2);
		font-weight: 400;
	}
	tbody th {
		font-weight: 600;
	}
	tr:not(.crit) th {
		font-weight: 400;
	}
	.gapcell {
		display: flex;
		align-items: center;
		gap: 0.5rem;
		flex-wrap: wrap;
	}
	.gauge {
		width: 120px;
		height: 16px;
		flex: none;
		min-width: 120px;
	}
	.gauge .ok {
		fill: color-mix(in srgb, var(--series-3) 25%, transparent);
	}
	.gauge .zero {
		stroke: var(--ink-2);
		stroke-width: 1;
	}
	.gauge .mark {
		fill: var(--ink);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.gauge .mark.good {
		fill: var(--series-3);
	}
	.gv {
		font-weight: 600;
		min-width: 5.5rem;
	}
	.muted {
		font-weight: 400;
		color: var(--ink-2);
	}
	.chk {
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.chk.good,
	span.good {
		color: var(--good);
		font-weight: 600;
	}
	.alg tr.sel {
		background: color-mix(in srgb, var(--series-2) 12%, transparent);
	}
	.alg td.eq {
		font-weight: 700;
	}
	.scroll {
		overflow-x: auto;
	}
	h3 {
		margin: 0;
		font-size: 1rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.bars {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		gap: 0.4rem;
	}
	.bars li {
		display: grid;
		grid-template-columns: 6rem minmax(80px, 1fr) 3.5rem;
		gap: 0.2rem 0.6rem;
		align-items: center;
		font-size: 0.88rem;
	}
	.bar {
		height: 14px;
		background: var(--surface-2);
		border-radius: 4px;
		overflow: hidden;
	}
	.fillbar {
		display: block;
		height: 100%;
		background: var(--series-1);
	}
	.dv {
		text-align: right;
		font-weight: 600;
	}
	.dn {
		grid-column: 2 / -1;
		font-size: 0.78rem;
		color: var(--ink-2);
	}
	.facts {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(12rem, 1fr));
		gap: 0.3rem 1rem;
		margin: 0;
	}
	.facts div {
		display: flex;
		justify-content: space-between;
		gap: 0.5rem;
		padding: 0.15rem 0.4rem;
		border-radius: 4px;
		font-size: 0.88rem;
	}
	.facts dt {
		color: var(--ink-2);
	}
	.facts dd {
		white-space: nowrap;
		margin: 0;
		font-weight: 600;
	}
	.facts .goal {
		background: color-mix(in srgb, var(--series-3) 20%, transparent);
	}
</style>
