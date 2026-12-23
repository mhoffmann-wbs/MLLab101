<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { inspections } from '#lib/data/inspections.ts';
	import {
		accuracyOf,
		averagePrecision,
		bestThreshold,
		misclassificationCost,
		countsAt,
		f1,
		falsePositiveRate,
		precision,
		precisionRecallCurve,
		recall,
		rocAuc,
		rocCurve,
		thresholdSweep,
		youden,
		type BinaryCounts
	} from '#lib/ml/evaluation.ts';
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

	type Goal = 'f1' | 'accuracy' | 'youden' | 'cost';

	const START_THRESHOLD = 0.5;
	const START_COST_RATIO = 10;
	const DOT_R = 3.6;

	const text = {
		en: {
			goalLabel: 'Goal',
			goalF1: 'F1',
			goalAccuracy: 'Accuracy',
			goalYouden: 'Youden J',
			goalCost: 'Cost',
			costRatio: 'A missed defect costs as much as … false alarms',
			costRow: 'Cost ({k} per miss, 1 per false alarm)',
			costNote:
				'Cost = false alarms + {k} × missed defects. Lower is better; flagging nothing costs {none}, flagging everything {all}.',
			threshold: 'Threshold',
			hint: 'Drag the line (or focus it and use the arrow keys). Parts to its right are flagged as defective.',
			handle: 'Threshold: parts with a score of {v} or more are flagged',
			run: 'Sweep the threshold',
			again: 'Sweep again',
			good: 'good parts',
			bad: 'defective parts',
			xAxis: 'Defect score',
			chart:
				'Dot plot of the defect score of 100 parts, good parts above and defective parts below, with a draggable threshold line. Parts to the right of the line are flagged as defective.',
			legGood: 'good part',
			legBad: 'defective part',
			legWrong: 'wrong decision',
			legYours: 'your threshold',
			legStep: 'algorithm, current step',
			legBest: 'best threshold',
			matrix: 'Confusion matrix',
			actual: 'Actual',
			predicted: 'Predicted',
			flagged: 'flagged',
			notFlagged: 'not flagged',
			actBad: 'defective',
			actGood: 'good',
			tp: 'TP, defect found',
			fn: 'FN, defect missed',
			fp: 'FP, false alarm',
			tn: 'TN, correctly passed',
			acc: 'Accuracy',
			prec: 'Precision',
			rec: 'Recall',
			f1: 'F1',
			fpr: 'False positive rate',
			youden: 'Youden J',
			bestBar: 'Best threshold',
			best: 'Best threshold for {goal}: from {t} on ({value}).',
			roc: 'ROC curve',
			rocChart:
				'ROC curve: false positive rate on the horizontal axis, recall on the vertical axis, with the diagonal for guessing and the point of the current threshold.',
			rocX: 'false positive rate',
			rocY: 'recall',
			auc: 'AUC = {v}',
			aucNote:
				'The AUC is the chance that a random defective part has a higher score than a random good one. It does not depend on the threshold.',
			curve: 'Goal over the threshold',
			curveChart:
				'Line chart of the chosen goal metric against the threshold, with the current threshold marked.',
			curveX: 'threshold',
			pr: 'Precision–recall curve',
			prChart:
				'Precision–recall curve: recall on the horizontal axis, precision on the vertical axis, with the share of defective parts as the baseline for guessing and the point of the current threshold.',
			prX: 'recall',
			prY: 'precision',
			ap: 'AP = {v}',
			prNote:
				'The precision–recall curve leaves out the true negatives, the {n} good parts that pass. Its baseline for guessing is the share of defects ({b}), not the diagonal. The average precision (AP) sums it up, like the AUC for the ROC curve.',
			infinity: '∞ (nothing flagged)'
		},
		de: {
			goalLabel: 'Ziel',
			goalF1: 'F1',
			goalAccuracy: 'Genauigkeit',
			goalYouden: 'Youden J',
			goalCost: 'Kosten',
			costRatio: 'Ein übersehener Fehler kostet so viel wie … Fehlalarme',
			costRow: 'Kosten ({k} pro Übersehen, 1 pro Fehlalarm)',
			costNote:
				'Kosten = Fehlalarme + {k} × übersehene Fehler. Kleiner ist besser; nichts zu markieren kostet {none}, alles zu markieren {all}.',
			threshold: 'Schwellenwert',
			hint: 'Zieh die Linie (oder fokussiere sie und nimm die Pfeiltasten). Teile rechts davon werden als fehlerhaft markiert.',
			handle: 'Schwellenwert: Teile mit einem Wert ab {v} werden markiert',
			run: 'Schwellenwert durchfahren',
			again: 'Noch einmal durchfahren',
			good: 'gute Teile',
			bad: 'fehlerhafte Teile',
			xAxis: 'Fehlerwert',
			chart:
				'Punktdiagramm des Fehlerwerts von 100 Teilen, gute Teile oben und fehlerhafte unten, mit einer verschiebbaren Schwellenlinie. Teile rechts der Linie werden als fehlerhaft markiert.',
			legGood: 'gutes Teil',
			legBad: 'fehlerhaftes Teil',
			legWrong: 'falsche Entscheidung',
			legYours: 'dein Schwellenwert',
			legStep: 'Algorithmus, aktueller Schritt',
			legBest: 'bester Schwellenwert',
			matrix: 'Konfusionsmatrix',
			actual: 'Tatsächlich',
			predicted: 'Vorhergesagt',
			flagged: 'markiert',
			notFlagged: 'nicht markiert',
			actBad: 'fehlerhaft',
			actGood: 'gut',
			tp: 'TP, Fehler gefunden',
			fn: 'FN, Fehler übersehen',
			fp: 'FP, Fehlalarm',
			tn: 'TN, richtig durchgelassen',
			acc: 'Genauigkeit',
			prec: 'Präzision',
			rec: 'Recall',
			f1: 'F1',
			fpr: 'Falsch-positiv-Rate',
			youden: 'Youden J',
			bestBar: 'Bester Schwellenwert',
			best: 'Bester Schwellenwert für {goal}: ab {t} ({value}).',
			roc: 'ROC-Kurve',
			rocChart:
				'ROC-Kurve: Falsch-positiv-Rate auf der waagerechten Achse, Recall auf der senkrechten, mit der Diagonale für Raten und dem Punkt des aktuellen Schwellenwerts.',
			rocX: 'Falsch-positiv-Rate',
			rocY: 'Recall',
			auc: 'AUC = {v}',
			aucNote:
				'Die AUC ist die Wahrscheinlichkeit, dass ein zufälliges fehlerhaftes Teil einen höheren Wert hat als ein zufälliges gutes. Sie hängt nicht vom Schwellenwert ab.',
			curve: 'Ziel über dem Schwellenwert',
			curveChart:
				'Liniendiagramm der gewählten Zielgröße über dem Schwellenwert, mit dem aktuellen Schwellenwert markiert.',
			curveX: 'Schwellenwert',
			pr: 'Precision-Recall-Kurve',
			prChart:
				'Precision-Recall-Kurve: Recall auf der waagerechten Achse, Präzision auf der senkrechten, mit dem Anteil fehlerhafter Teile als Grundlinie für Raten und dem Punkt des aktuellen Schwellenwerts.',
			prX: 'Recall',
			prY: 'Präzision',
			ap: 'AP = {v}',
			prNote:
				'Die Precision-Recall-Kurve lässt die richtig Negativen weg, die {n} guten Teile, die durchgehen. Ihre Grundlinie für Raten ist der Anteil der Fehler ({b}), nicht die Diagonale. Die Average Precision (AP) fasst sie zusammen, wie die AUC die ROC-Kurve.',
			infinity: '∞ (nichts markiert)'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	const parts = inspections();
	const scores = parts.map((p) => p.score);
	const labels = parts.map((p) => p.label);
	const sweep = thresholdSweep(labels, scores);
	const roc = rocCurve(labels, scores);
	const auc = rocAuc(labels, scores);
	const nPos = labels.filter((l) => l === 1).length;
	const nNeg = labels.length - nPos;
	const pr = precisionRecallCurve(labels, scores);
	const ap = averagePrecision(labels, scores);
	const prevalence = nPos / labels.length;

	let mode = $state<'manual' | 'model'>('manual');
	let goal = $state<Goal>('f1');
	let costRatio = $state(START_COST_RATIO);
	const cost = (c: BinaryCounts) => misclassificationCost(c, { fn: costRatio, fp: 1 });

	const metrics: Record<Goal, (c: BinaryCounts) => number> = $derived({
		f1,
		accuracy: accuracyOf,
		youden,
		cost
	});
	/** Cost is the only goal where lower is better. */
	const lower = $derived(goal === 'cost');

	let threshold = $state(START_THRESHOLD);
	let ran = $state(false);
	const stepper = new Stepper({ interval: 60 });
	$effect(() => () => stepper.pause());

	const metric = $derived(metrics[goal]);
	const bestRaw = $derived(bestThreshold(labels, scores, lower ? (c) => -metric(c) : metric));
	const best = $derived({ ...bestRaw, value: lower ? -bestRaw.value : bestRaw.value });
	const costNone = $derived(cost(sweep[0]));
	const costAll = $derived(cost(sweep[sweep.length - 1]));
	const goalMax = $derived(lower ? Math.max(...sweep.map(cost)) : 1);
	const showingAlg = $derived(mode === 'model' && ran);
	const shownT = $derived(showingAlg ? sweep[stepper.index].threshold : threshold);
	const counts = $derived(countsAt(labels, scores, shownT));
	const shownValue = $derived(metric(counts));
	const tprNow = $derived(recall(counts));
	const fprNow = $derived(falsePositiveRate(counts));
	const sweepDone = $derived(showingAlg && stepper.atEnd);
	/** Sweep points so far (finite thresholds only) for the goal curve. */
	const curvePoints = $derived(
		sweep
			.slice(1, showingAlg ? stepper.index + 1 : undefined)
			.map((p) => ({ x: p.threshold, y: metric(p) }))
	);
	const tracePoints = $derived(
		sweep.slice(0, stepper.index + 1).map((p) => ({ x: p.fp / nNeg, y: p.tp / nPos }))
	);
	/** The PR curve so far; it starts at (recall 0, precision 1) like sklearn's. */
	const prTrace = $derived([
		{ x: 0, y: 1 },
		...sweep.slice(1, stepper.index + 1).map((p) => ({ x: p.tp / nPos, y: precision(p) }))
	]);
	/** Nothing flagged: precision is undefined, drawn at the curve's start (1). */
	const precNow = $derived(counts.tp + counts.fp === 0 ? 1 : precision(counts));

	function run() {
		ran = true;
		stepper.load(sweep.length);
	}

	function reset() {
		stepper.pause();
		threshold = START_THRESHOLD;
		costRatio = START_COST_RATIO;
		ran = false;
		stepper.load(0, { play: false });
	}

	const round2 = (v: number) => Math.min(1, Math.max(0, Math.round(v * 100) / 100));

	// Threshold handle: pointer, touch and keyboard
	let area = $state<SVGRectElement>();
	let dragging = $state(false);
	function onKey(e: KeyboardEvent) {
		const k = e.shiftKey ? 0.1 : 0.01;
		if (e.key === 'ArrowRight' || e.key === 'ArrowUp') threshold = round2(threshold + k);
		else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') threshold = round2(threshold - k);
		else if (e.key === 'Home') threshold = 0;
		else if (e.key === 'End') threshold = 1;
		else return;
		e.preventDefault();
	}

	/** Deterministic dot-plot stacking: each dot goes into the lowest row with room. */
	function stack(idx: number[], sx: (v: number) => number): number[] {
		const order = idx
			.map((i) => ({ i, px: sx(scores[i]) }))
			.sort((a, b) => a.px - b.px || a.i - b.i);
		const lastInRow: number[] = [];
		const rows = new Array<number>(scores.length).fill(0);
		for (const { i, px } of order) {
			let r = 0;
			while (lastInRow[r] !== undefined && px - lastInRow[r] < DOT_R * 2 + 0.5) r++;
			lastInRow[r] = px;
			rows[i] = r;
		}
		return rows;
	}
	const goodIdx = labels.flatMap((l, i) => (l === 0 ? [i] : []));
	const badIdx = labels.flatMap((l, i) => (l === 1 ? [i] : []));

	let boxWidth = $state(0);
	const rocHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.5, 240), 330)));

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const goalOptions = $derived([
		{ value: 'f1' as const, label: L.goalF1 },
		{ value: 'accuracy' as const, label: L.goalAccuracy },
		{ value: 'youden' as const, label: L.goalYouden },
		{ value: 'cost' as const, label: L.goalCost }
	]);
	const goalName = $derived(
		{ f1: L.goalF1, accuracy: L.goalAccuracy, youden: L.goalYouden, cost: L.goalCost }[goal]
	);
	const legendItems = $derived([
		{ label: L.legGood, color: 'var(--series-1)', kind: 'dot' as const },
		{ label: L.legBad, color: 'var(--series-2)', kind: 'dot' as const },
		{ label: L.legWrong, color: 'var(--ink)', kind: 'dot' as const },
		{ label: L.legYours, color: 'var(--series-3)', dashed: mode === 'model' },
		...(showingAlg ? [{ label: L.legStep, color: 'var(--series-2)' }] : []),
		...(sweepDone ? [{ label: L.legBest, color: 'var(--ink)', dashed: true }] : [])
	]);
	const f2 = (v: number) => fmt(lang, v, 2);
	const fmtPct = (v: number) => `${fmt(lang, v * 100, 0)} %`;
	const fmtGoal = $derived(
		goal === 'accuracy' ? fmtPct : lower ? (v: number) => fmt(lang, v, 0) : f2
	);
	const fmtT = (v: number) => (Number.isFinite(v) ? f2(v) : '∞');
	const accent = $derived(showingAlg ? 'var(--series-2)' : 'var(--series-3)');
</script>

<div class="panel sim">
	<div class="fields">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		<div class="field">
			<span class="label">{L.goalLabel}</span>
			<SegmentedControl label={L.goalLabel} options={goalOptions} bind:value={goal} />
		</div>
	</div>
	{#if lower}
		<div class="controls">
			<Slider
				label={L.costRatio}
				bind:value={costRatio}
				min={1}
				max={20}
				step={1}
				format={(v) => `${fmt(lang, v, 0)}`}
			/>
		</div>
	{/if}

	{#if mode === 'manual'}
		<div class="controls">
			<Slider
				label={L.threshold}
				bind:value={threshold}
				min={0}
				max={1}
				step={0.01}
				format={(v) => f2(v)}
			/>
			<div class="buttons">
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		</div>
	{:else}
		<div class="controls">
			<div class="buttons">
				<Button variant="primary" onclick={run}>{ran ? L.again : L.run}</Button>
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		</div>
		<PlayControls {stepper} />
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.chart} height={290} margin={{ top: 14, right: 16, bottom: 44, left: 16 }}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([0, 1]).range([0, innerWidth])}
					{@const band = innerHeight / 2}
					{@const gRows = stack(goodIdx, x)}
					{@const bRows = stack(badIdx, x)}
					{@const maxRow = Math.max(1, ...gRows, ...bRows) + 1}
					{@const rowH = Math.min(DOT_R * 2 + 0.8, (band - 26) / maxRow)}
					{@const lineX = x(Math.min(shownT, 1))}
					<rect
						bind:this={area}
						width={innerWidth}
						height={innerHeight}
						fill="transparent"
						role="presentation"
					/>
					<rect
						class="flag"
						x={lineX}
						width={Math.max(0, innerWidth - lineX)}
						height={innerHeight}
					/>
					<line class="sep" x1="0" x2={innerWidth} y1={band} y2={band} />
					<text class="band" x={innerWidth} y="10" text-anchor="end">{L.good}</text>
					<text class="band" x="0" y={band + 16}>{L.bad}</text>
					<AxisX scale={x} {innerHeight} ticks={10} format={(v) => f2(v)} label={L.xAxis} />
					{#each [{ idx: goodIdx, rows: gRows, base: band - 8 - DOT_R, color: 'var(--series-1)' }, { idx: badIdx, rows: bRows, base: innerHeight - 4 - DOT_R, color: 'var(--series-2)' }] as g, k (k)}
						{#each g.idx as i (i)}
							{@const cx = x(scores[i])}
							{@const cy = g.base - g.rows[i] * rowH}
							{#if scores[i] >= shownT !== (labels[i] === 1)}
								<circle class="wrong" {cx} {cy} r={DOT_R + 2.5} />
							{/if}
							<circle class="pt" {cx} {cy} r={DOT_R} fill={g.color} />
						{/each}
					{/each}
					{#if mode === 'model'}
						<line
							class="tline"
							x1={x(threshold)}
							x2={x(threshold)}
							y2={innerHeight}
							stroke="var(--series-3)"
							stroke-dasharray="5 4"
						/>
					{/if}
					{#if sweepDone}
						<line
							class="tline"
							x1={x(Math.min(best.threshold, 1))}
							x2={x(Math.min(best.threshold, 1))}
							y2={innerHeight}
							stroke="var(--ink)"
							stroke-dasharray="2 4"
						/>
					{/if}
					{#if mode === 'manual' || showingAlg}
						<line
							class="tline"
							x1={lineX}
							x2={lineX}
							y2={innerHeight}
							stroke={accent}
							stroke-width="2.5"
						/>
					{/if}
					{#if mode === 'manual'}
						<g
							class="handle"
							class:dragging
							role="slider"
							tabindex="0"
							aria-valuemin="0"
							aria-valuemax="1"
							aria-valuenow={threshold}
							aria-valuetext={fill(L.handle, { v: f2(threshold) })}
							aria-label={fill(L.handle, { v: f2(threshold) })}
							onkeydown={onKey}
							onpointerdown={(e) => {
								(e.currentTarget as SVGGElement).setPointerCapture(e.pointerId);
								dragging = true;
							}}
							onpointermove={(e) => {
								if (dragging) {
									const box = area!.getBoundingClientRect();
									threshold = round2(x.invert(((e.clientX - box.left) / box.width) * innerWidth));
								}
							}}
							onpointerup={() => (dragging = false)}
							onpointercancel={() => (dragging = false)}
						>
							<rect class="hit" x={lineX - 12} width="24" height={innerHeight} />
							<rect class="knob" x={lineX - 6} y={band - 11} width="12" height="22" rx="4" />
						</g>
					{/if}
				{/snippet}
			</Chart>
			{#if mode === 'manual'}<p class="hint">{L.hint}</p>{/if}
			<Legend items={legendItems} />
		</div>

		<div class="readout">
			<p class="thr tabular">
				{L.threshold}: <strong>{Number.isFinite(shownT) ? f2(shownT) : L.infinity}</strong>
			</p>
			<table class="cm tabular">
				<caption>{L.matrix}</caption>
				<thead>
					<tr>
						<td class="corner"></td>
						<th scope="col" colspan="2" class="span">{L.predicted}</th>
					</tr>
					<tr>
						<td class="corner"></td>
						<th scope="col">{L.flagged}</th>
						<th scope="col">{L.notFlagged}</th>
					</tr>
				</thead>
				<tbody>
					<tr>
						<th scope="row">{L.actual}<br />{L.actBad}</th>
						<td class="ok"><strong>{counts.tp}</strong><span>{L.tp}</span></td>
						<td class="err"><strong>{counts.fn}</strong><span>{L.fn}</span></td>
					</tr>
					<tr>
						<th scope="row">{L.actual}<br />{L.actGood}</th>
						<td class="err"><strong>{counts.fp}</strong><span>{L.fp}</span></td>
						<td class="ok"><strong>{counts.tn}</strong><span>{L.tn}</span></td>
					</tr>
				</tbody>
			</table>
			<dl class="rates tabular">
				<div class:goal={goal === 'accuracy'}>
					<dt>{L.acc}</dt>
					<dd>{fmtPct(accuracyOf(counts))}</dd>
				</div>
				<div>
					<dt>{L.prec}</dt>
					<dd>{f2(precision(counts))}</dd>
				</div>
				<div>
					<dt>{L.rec}</dt>
					<dd>{f2(tprNow)}</dd>
				</div>
				<div class:goal={goal === 'f1'}>
					<dt>{L.f1}</dt>
					<dd>{f2(f1(counts))}</dd>
				</div>
				<div>
					<dt>{L.fpr}</dt>
					<dd>{f2(fprNow)}</dd>
				</div>
				<div class:goal={goal === 'youden'}>
					<dt>{L.youden}</dt>
					<dd>{f2(youden(counts))}</dd>
				</div>
				{#if lower}
					<div class="goal wide">
						<dt>{fill(L.costRow, { k: costRatio })}</dt>
						<dd>{fmt(lang, cost(counts), 0)}</dd>
					</div>
				{/if}
			</dl>
			<Scoreboard
				metric={goalName}
				yoursLabel={showingAlg ? t(lang, 'fit.current') : undefined}
				yoursColor={showingAlg ? 'var(--series-2)' : undefined}
				bestLabel={L.bestBar}
				yours={shownValue}
				best={best.value}
				format={fmtGoal}
				higherIsBetter={!lower}
			/>
			<p class="note">
				{fill(L.best, { goal: goalName, t: fmtT(best.threshold), value: fmtGoal(best.value) })}
			</p>
			{#if lower}
				<p class="note">
					{fill(L.costNote, {
						k: costRatio,
						none: fmt(lang, costNone, 0),
						all: fmt(lang, costAll, 0)
					})}
				</p>
			{/if}
		</div>
	</div>

	<div class="curves">
		<div>
			<h3>{L.roc}</h3>
			<Chart
				label={L.rocChart}
				height={rocHeight}
				margin={{ top: 10, right: 16, bottom: 44, left: 52 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([0, 1]).range([0, innerWidth])}
					{@const y = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} grid ticks={5} label={L.rocY} format={(v) => f2(v)} />
					<AxisX scale={x} {innerHeight} ticks={5} label={L.rocX} format={(v) => f2(v)} />
					<Line
						points={[
							{ x: 0, y: 0 },
							{ x: 1, y: 1 }
						]}
						xScale={x}
						yScale={y}
						color="var(--ink-2)"
						dashed
						width={1.5}
					/>
					{#if showingAlg}
						<Line points={tracePoints} xScale={x} yScale={y} color="var(--series-2)" width={2.5} />
					{:else}
						<Line
							points={roc.fpr.map((f, i) => ({ x: f, y: roc.tpr[i] }))}
							xScale={x}
							yScale={y}
							color="var(--series-1)"
							width={2.5}
						/>
					{/if}
					{#if sweepDone}
						<circle class="mark ring" cx={x(best.fp / nNeg)} cy={y(best.tp / nPos)} r="9" />
					{/if}
					<circle class="mark" cx={x(fprNow)} cy={y(tprNow)} r="5.5" fill={accent} />
					<text class="auc" x={innerWidth - 6} y={innerHeight - 10} text-anchor="end">
						{fill(L.auc, { v: f2(auc) })}
					</text>
				{/snippet}
			</Chart>
		</div>
		<div>
			<h3>{L.pr}</h3>
			<Chart
				label={L.prChart}
				height={rocHeight}
				margin={{ top: 10, right: 16, bottom: 44, left: 52 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([0, 1]).range([0, innerWidth])}
					{@const y = scaleLinear().domain([0, 1]).range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} grid ticks={5} label={L.prY} format={(v) => f2(v)} />
					<AxisX scale={x} {innerHeight} ticks={5} label={L.prX} format={(v) => f2(v)} />
					<Line
						points={[
							{ x: 0, y: prevalence },
							{ x: 1, y: prevalence }
						]}
						xScale={x}
						yScale={y}
						color="var(--ink-2)"
						dashed
						width={1.5}
					/>
					{#if showingAlg}
						<Line points={prTrace} xScale={x} yScale={y} color="var(--series-2)" width={2.5} />
					{:else}
						<Line
							points={pr.recall.map((r, i) => ({ x: r, y: pr.precision[i] }))}
							xScale={x}
							yScale={y}
							color="var(--series-1)"
							width={2.5}
						/>
					{/if}
					{#if sweepDone}
						<circle
							class="mark ring"
							cx={x(best.tp / nPos)}
							cy={y(best.tp + best.fp === 0 ? 1 : precision(best))}
							r="9"
						/>
					{/if}
					<circle class="mark" cx={x(tprNow)} cy={y(precNow)} r="5.5" fill={accent} />
					<text class="auc" x="6" y={innerHeight - 10}>{fill(L.ap, { v: f2(ap) })}</text>
				{/snippet}
			</Chart>
		</div>
		<div>
			<h3>{L.curve}</h3>
			<Chart
				label={L.curveChart}
				height={rocHeight}
				margin={{ top: 10, right: 16, bottom: 44, left: 52 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain([0, 1]).range([0, innerWidth])}
					{@const y = scaleLinear().domain([0, goalMax]).range([innerHeight, 0])}
					<AxisY
						scale={y}
						{innerWidth}
						grid
						ticks={5}
						format={(v) => (lower ? fmt(lang, v, 0) : f2(v))}
						label={goalName}
					/>
					<AxisX scale={x} {innerHeight} ticks={5} label={L.curveX} format={(v) => f2(v)} />
					<Line
						points={curvePoints}
						xScale={x}
						yScale={y}
						color={showingAlg ? 'var(--series-2)' : 'var(--series-1)'}
						width={2.5}
					/>
					{#if sweepDone}
						<circle
							class="mark ring"
							cx={x(Math.min(best.threshold, 1))}
							cy={y(best.value)}
							r="9"
						/>
					{/if}
					<circle
						class="mark"
						cx={x(Math.min(shownT, 1))}
						cy={y(shownValue)}
						r="5.5"
						fill={accent}
					/>
				{/snippet}
			</Chart>
		</div>
	</div>
	<p class="note">{L.aucNote}</p>
	<p class="note">{fill(L.prNote, { n: nNeg, b: f2(prevalence) })}</p>
</div>

<PythonPanel code={python({ parts, threshold: round2(threshold), goal, costRatio })} />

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
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(240px, 1fr);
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
	.flag {
		fill: var(--ink);
		opacity: 0.07;
		pointer-events: none;
	}
	.sep {
		stroke: var(--axis);
		stroke-width: 1;
		stroke-dasharray: 2 4;
	}
	.band {
		font-size: 12px;
		fill: var(--ink-2);
	}
	.pt {
		stroke: var(--surface);
		stroke-width: 0.8;
		pointer-events: none;
	}
	.wrong {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.4;
		pointer-events: none;
	}
	.tline {
		stroke-width: 2;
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
	.mark {
		stroke: var(--surface);
		stroke-width: 2;
		pointer-events: none;
	}
	.mark.ring {
		fill: none;
		stroke: var(--ink);
		stroke-width: 1.5;
		stroke-dasharray: 3 3;
	}
	.auc {
		font-size: 13px;
		font-weight: 700;
		fill: var(--ink);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
	}
	.thr {
		margin: 0;
	}
	.cm {
		width: 100%;
		border-collapse: separate;
		border-spacing: 3px;
		font-size: 0.85rem;
	}
	.cm caption {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
	}
	.cm th {
		font-weight: 600;
		color: var(--ink-2);
		text-align: center;
		padding: 0.2rem 0.3rem;
	}
	.cm th[scope='row'] {
		text-align: left;
		width: 5.5rem;
	}
	.cm td {
		text-align: center;
		padding: 0.4rem 0.3rem;
		border-radius: 6px;
		color: var(--ink);
	}
	.cm td.corner {
		padding: 0;
	}
	.cm td strong {
		display: block;
		font-size: 1.4rem;
		line-height: 1.2;
	}
	.cm td span {
		font-size: 0.75rem;
		color: var(--ink-2);
	}
	.cm td.ok {
		background: color-mix(in srgb, var(--series-1) 16%, transparent);
	}
	.cm td.err {
		background: color-mix(in srgb, var(--critical) 14%, transparent);
	}
	.rates {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(7.5rem, 1fr));
		gap: 0.3rem 0.8rem;
		align-items: start;
		margin: 0;
	}
	.rates div {
		display: flex;
		justify-content: space-between;
		gap: 0.5rem;
		font-size: 0.85rem;
		padding: 0.1rem 0.3rem;
		border-radius: 4px;
	}
	.rates dt {
		color: var(--ink-2);
	}
	.rates dd {
		margin: 0;
		font-weight: 600;
	}
	.rates .wide {
		grid-column: 1 / -1;
	}
	.rates .goal {
		background: color-mix(in srgb, var(--series-3) 20%, transparent);
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.curves {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
		gap: 1rem 1.5rem;
	}
	h3 {
		margin: 0 0 0.25rem;
		font-size: 0.95rem;
	}
	@media (max-width: 720px) {
		.main,
		.curves {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
