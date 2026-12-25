<script lang="ts">
	import { scaleBand, scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { logLossLogistic } from '#lib/ml/logistic.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import LossSurface from '#lib/viz/LossSurface.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Button from '#lib/ui/Button.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import {
		ranks,
		ranksSigned,
		variant,
		type CoefFeature,
		type Twin,
		type Units
	} from './variants.ts';

	type Scale = 'raw' | 'std';
	interface Setting {
		units: Units;
		scale: Scale;
		twin: Twin;
	}

	/** The algorithm's tour: the same logistic regression, written down six ways. */
	const STEPS: Setting[] = [
		{ units: 'k', scale: 'raw', twin: 'off' },
		{ units: 'eur', scale: 'raw', twin: 'off' },
		{ units: 'eur', scale: 'std', twin: 'off' },
		{ units: 'k', scale: 'std', twin: 'off' },
		{ units: 'k', scale: 'std', twin: 'on' },
		{ units: 'k', scale: 'raw', twin: 'on' }
	];

	const text = {
		en: {
			scenario:
				'A bank fits a logistic regression on its 240 training applications and reads the coefficients like a list of reasons. The model: log-odds of repayment from income, debt ratio, years in job and the application number.',
			question:
				'Which feature matters most for repayment? Pick it from the raw coefficients below.',
			questionLabel: 'Your pick',
			pickHint: 'Pick one to unlock the switches.',
			switches: 'Rewrite the model',
			units: 'Income in',
			unitsK: 'k€',
			unitsEur: '€',
			scale: 'Coefficients',
			scaleRaw: 'per unit',
			scaleStd: 'per standard deviation',
			twin: 'Add a correlated twin',
			twinOff: 'no',
			twinOn: 'age next to years in job',
			features: {
				income: 'Income',
				debtRatio: 'Debt ratio (%)',
				yearsInJob: 'Years in job',
				age: 'Age (years)',
				code: 'Application no.'
			},
			incomeUnit: { k: 'Income (k€)', eur: 'Income (€)' },
			chart:
				'Bar chart of the coefficients of the logistic regression, one horizontal bar per feature, to the right when the feature raises the log-odds of repayment and to the left when it lowers them.',
			axisRaw: 'coefficient: change in log-odds per unit',
			axisStd: 'coefficient: change in log-odds per standard deviation',
			pickedMark: 'your pick',
			acc: 'Test accuracy',
			ll: 'Test log loss',
			trainLl: 'Training log loss',
			vsStart: 'Start (income in k€, no age): {acc}, {ll}',
			sameModel:
				'The predictions barely change: the bars move, the model does not. {n} test rows, so one more correct row is {pct} accuracy.',
			metric: '|coefficient per standard deviation|',
			yourPick: 'Your pick',
			largest: 'Largest',
			matched: 'Right: income has the largest effect per standard deviation.',
			revealRight:
				'Your pick, {pick}, has the largest coefficient per standard deviation ({v}). The raw coefficients did not say so on their own: they depend on the unit of every column.',
			revealWrong:
				'Per standard deviation, {top} has the largest coefficient ({v}); your pick, {pick}, has {w}. Flip the switches to see why the raw numbers pointed elsewhere.',
			noteUnits:
				'In euros the income coefficient is 1000 times smaller, the application number (values in the thousands) looks irrelevant, and the model is exactly the same.',
			noteTwin:
				'Years in job and age move together (correlation 0.79). Years in job now gets {y} instead of {y0} and age gets {a}, although age has no effect of its own. The test log loss moves from {l0} to {l}.',
			surfaceTitle: 'The loss over the two coefficients',
			surfaceChart:
				'Contour map of the training log loss over the coefficient of years in job (horizontal) and the coefficient of age (vertical), with all other coefficients fixed. The dark region is a long, narrow, slanted valley; the fitted coefficients are a point in it.',
			surfaceX: 'years in job (per standard deviation)',
			surfaceY: 'age (per sd)',
			surfacePoint: 'fitted coefficients: years in job {a}, age {b}',
			surfaceNote:
				'Blue marks where the training log loss is within 0.06 of its minimum, darker means lower; every other coefficient stays at its fitted value. The valley is long and narrow: along it the loss hardly changes, so the data cannot say how to split the effect between the two columns. A small change in the data moves the fit along the valley.',
			run: 'Rewrite the model step by step',
			again: 'Again',
			stepCaption: [
				'Start: income in k€, one coefficient per unit of each column.',
				'Income in € instead of k€: its coefficient shrinks 1000-fold and its bar disappears. Predictions: unchanged.',
				'Per standard deviation: every coefficient measures the change in log-odds for one typical step of its column. The unit no longer matters.',
				'Back to k€, still per standard deviation: identical bars, in any unit.',
				'Add age, the correlated twin of years in job: the effect is shared out between the two.',
				'Raw coefficients with age: years in job changes by a fifth, and nobody changed the question.'
			],
			rankTitle: 'Three rankings of the same model',
			rankNote:
				'Permutation importance: how much the log loss on the 120 test rows rises when the column is shuffled (mean of 5 shufflings). A value smaller than its spread counts as zero.',
			colFeature: 'Feature',
			colRaw: 'Raw coefficient',
			colStd: 'Per standard deviation',
			colPerm: 'Permutation importance',
			zero: '≈ 0',
			rankHeading:
				'The raw ranking depends on the units. The per-sd ranking shows how strongly the fitted line reacts. Only the permutation ranking asks what the predictions on new rows lose.',
			rankNoise:
				'The application number is pure noise, yet its coefficient per standard deviation ({c}) is almost as large as that of years in job ({y}). The fit has used it on the training rows; on the test rows it is worth nothing.'
		},
		de: {
			scenario:
				'Eine Bank passt eine logistische Regression an ihre 240 Trainingsanträge an und liest die Koeffizienten wie eine Liste von Gründen. Das Modell: Log-Odds der Rückzahlung aus Einkommen, Schuldenquote, Jahren im Job und Antragsnummer.',
			question:
				'Welches Merkmal ist für die Rückzahlung am wichtigsten? Wähle es anhand der rohen Koeffizienten unten.',
			questionLabel: 'Deine Wahl',
			pickHint: 'Wähle eins, dann werden die Schalter frei.',
			switches: 'Das Modell umschreiben',
			units: 'Einkommen in',
			unitsK: 'T€',
			unitsEur: '€',
			scale: 'Koeffizienten',
			scaleRaw: 'pro Einheit',
			scaleStd: 'pro Standardabweichung',
			twin: 'Korrelierten Zwilling ergänzen',
			twinOff: 'nein',
			twinOn: 'Alter neben Jahren im Job',
			features: {
				income: 'Einkommen',
				debtRatio: 'Schuldenquote (%)',
				yearsInJob: 'Jahre im Job',
				age: 'Alter (Jahre)',
				code: 'Antragsnummer'
			},
			incomeUnit: { k: 'Einkommen (T€)', eur: 'Einkommen (€)' },
			chart:
				'Balkendiagramm der Koeffizienten der logistischen Regression, ein waagerechter Balken je Merkmal, nach rechts, wenn das Merkmal die Log-Odds der Rückzahlung erhöht, nach links, wenn es sie senkt.',
			axisRaw: 'Koeffizient: Änderung der Log-Odds pro Einheit',
			axisStd: 'Koeffizient: Änderung der Log-Odds pro Standardabweichung',
			pickedMark: 'deine Wahl',
			acc: 'Genauigkeit (Test)',
			ll: 'Log-Loss (Test)',
			trainLl: 'Log-Loss (Training)',
			vsStart: 'Start (Einkommen in T€, ohne Alter): {acc}, {ll}',
			sameModel:
				'Die Vorhersagen ändern sich kaum: Die Balken wandern, das Modell nicht. {n} Testzeilen, eine richtige Zeile mehr sind also {pct} Genauigkeit.',
			metric: '|Koeffizient pro Standardabweichung|',
			yourPick: 'Deine Wahl',
			largest: 'Größter',
			matched: 'Richtig: Das Einkommen hat pro Standardabweichung den größten Effekt.',
			revealRight:
				'Deine Wahl, {pick}, hat den größten Koeffizienten pro Standardabweichung ({v}). Die rohen Koeffizienten haben das nicht von allein verraten: Sie hängen von der Einheit jeder Spalte ab.',
			revealWrong:
				'Pro Standardabweichung hat {top} den größten Koeffizienten ({v}); deine Wahl, {pick}, hat {w}. Leg die Schalter um und sieh, warum die rohen Zahlen woanders hinzeigten.',
			noteUnits:
				'In Euro ist der Einkommenskoeffizient 1000-mal kleiner, die Antragsnummer (Werte im Tausenderbereich) wirkt bedeutungslos, und das Modell ist exakt dasselbe.',
			noteTwin:
				'Jahre im Job und Alter laufen gemeinsam (Korrelation 0,79). Jahre im Job bekommt jetzt {y} statt {y0}, das Alter {a}, obwohl das Alter für sich keinen Effekt hat. Der Test-Log-Loss geht von {l0} auf {l}.',
			surfaceTitle: 'Der Loss über den beiden Koeffizienten',
			surfaceChart:
				'Höhenlinienkarte des Trainings-Log-Loss über dem Koeffizienten von Jahre im Job (waagerecht) und dem Koeffizienten des Alters (senkrecht), alle anderen Koeffizienten fest. Der dunkle Bereich ist ein langes, schmales, schräges Tal; die angepassten Koeffizienten sind ein Punkt darin.',
			surfaceX: 'Jahre im Job (pro Standardabweichung)',
			surfaceY: 'Alter (pro SD)',
			surfacePoint: 'angepasste Koeffizienten: Jahre im Job {a}, Alter {b}',
			surfaceNote:
				'Blau markiert, wo der Trainings-Log-Loss höchstens 0,06 über seinem Minimum liegt, dunkler heißt kleiner; alle anderen Koeffizienten bleiben bei ihrem angepassten Wert. Das Tal ist lang und schmal: Entlang davon ändert sich der Loss kaum, die Daten können also nicht sagen, wie sich der Effekt auf die beiden Spalten verteilt. Eine kleine Änderung der Daten schiebt die Anpassung im Tal entlang.',
			run: 'Das Modell Schritt für Schritt umschreiben',
			again: 'Noch einmal',
			stepCaption: [
				'Start: Einkommen in T€, ein Koeffizient pro Einheit jeder Spalte.',
				'Einkommen in € statt T€: Der Koeffizient schrumpft auf ein Tausendstel, sein Balken verschwindet. Vorhersagen: unverändert.',
				'Pro Standardabweichung: Jeder Koeffizient misst die Änderung der Log-Odds für einen typischen Schritt seiner Spalte. Die Einheit spielt keine Rolle mehr.',
				'Zurück zu T€, weiter pro Standardabweichung: identische Balken, in jeder Einheit.',
				'Das Alter ergänzen, der korrelierte Zwilling von Jahre im Job: Der Effekt wird zwischen beiden aufgeteilt.',
				'Rohe Koeffizienten mit Alter: Jahre im Job ändert sich um ein Fünftel, und niemand hat die Frage geändert.'
			],
			rankTitle: 'Drei Rangfolgen desselben Modells',
			rankNote:
				'Permutationswichtigkeit: wie stark der Log-Loss auf den 120 Testzeilen steigt, wenn die Spalte gemischt wird (Mittel aus 5 Mischungen). Ein Wert, der kleiner ist als seine Streuung, gilt als null.',
			colFeature: 'Merkmal',
			colRaw: 'Roher Koeffizient',
			colStd: 'Pro Standardabweichung',
			colPerm: 'Permutationswichtigkeit',
			zero: '≈ 0',
			rankHeading:
				'Die rohe Rangfolge hängt von den Einheiten ab. Die Rangfolge pro Standardabweichung zeigt, wie stark die angepasste Gerade reagiert. Erst die Permutationsrangfolge fragt, was die Vorhersagen für neue Zeilen verlieren.',
			rankNoise:
				'Die Antragsnummer ist reines Rauschen, und doch ist ihr Koeffizient pro Standardabweichung ({c}) fast so groß wie der von Jahre im Job ({y}). Die Anpassung hat sie auf den Trainingszeilen genutzt; auf den Testzeilen ist sie nichts wert.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	/** A coefficient with about two significant digits, without exponent. */
	const num = (v: number) => {
		const a = Math.abs(v);
		const digits =
			a === 0 ? 2 : a >= 0.1 ? 3 : Math.min(7, Math.max(2, 1 - Math.floor(Math.log10(a))));
		return fmt(lang, v, digits);
	};
	const f2 = (v: number) => fmt(lang, v, 2);
	const f4 = (v: number) => fmt(lang, v, 4);
	const pct1 = (v: number) => `${fmt(lang, v * 100, 1)} %`;

	let mode = $state<'manual' | 'model'>('manual');
	let units = $state<Units>('k');
	let scale = $state<Scale>('raw');
	let twin = $state<Twin>('off');
	let pick = $state<CoefFeature | ''>('');
	let ran = $state(false);
	const stepper = new Stepper({ interval: 1800 });
	$effect(() => () => stepper.pause());

	const showingAlg = $derived(mode === 'model' && ran);
	const shown = $derived<Setting>(showingAlg ? STEPS[stepper.index] : { units, scale, twin });
	const v = $derived(variant(shown.units, shown.twin));
	const start = variant('k', 'off');
	const startTwin = variant('k', 'on');
	const nTest = 120;

	const features = $derived(v.features);
	const values = $derived(scale_(v.model.weights, v.std, shown.scale));
	function scale_(raw: number[], std: number[], s: Scale) {
		return s === 'raw' ? raw : std;
	}
	const absStd = $derived(v.std.map(Math.abs));
	const topStd = $derived(absStd.indexOf(Math.max(...absStd)));
	const label = (f: CoefFeature) => (f === 'income' ? L.incomeUnit[shown.units] : L.features[f]);

	const pickOptions = $derived(
		(['income', 'debtRatio', 'yearsInJob', 'code'] as const).map((f) => ({
			value: f,
			label: L.features[f].replace(' (%)', '')
		}))
	);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const unitOptions = $derived([
		{ value: 'k' as const, label: L.unitsK },
		{ value: 'eur' as const, label: L.unitsEur }
	]);
	const scaleOptions = $derived([
		{ value: 'raw' as const, label: L.scaleRaw },
		{ value: 'std' as const, label: L.scaleStd }
	]);
	const twinOptions = $derived([
		{ value: 'off' as const, label: L.twinOff },
		{ value: 'on' as const, label: L.twinOn }
	]);

	const pickIndex = $derived(pick ? features.indexOf(pick) : -1);
	const reveal = $derived(
		pick
			? fill(pickIndex === topStd ? L.revealRight : L.revealWrong, {
					pick: L.features[pick].replace(' (%)', ''),
					top: L.features[features[topStd]].replace(' (%)', ''),
					v: f2(absStd[topStd]),
					w: f2(absStd[pickIndex])
				})
			: ''
	);

	function run() {
		ran = true;
		stepper.load(STEPS.length);
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		ran = false;
		units = 'k';
		scale = 'raw';
		twin = 'off';
		pick = '';
	}

	// Ranking table
	const rawRank = $derived(ranks(v.model.weights));
	const stdRank = $derived(ranks(v.std));
	const permRank = $derived(ranksSigned(v.permutation.mean));
	const codeIdx = $derived(features.indexOf('code'));
	const yearsIdx = $derived(features.indexOf('yearsInJob'));

	// Bar chart
	let boxWidth = $state(0);
	const maxAbs = $derived(Math.max(...values.map(Math.abs)));
	const barHeight = $derived(features.length * 44 + 56);

	// Loss surface over the two coefficients of years in job and age, per standard deviation
	const SURF = { a: [-0.4, 1.6], b: [-1.1, 0.9] } as const;
	const surfLoss = $derived((a: number, b: number) => {
		const weights = v.model.weights.slice();
		weights[2] = a / v.sd[2];
		weights[3] = b / (v.sd[3] ?? 1);
		// capped, so that the contours resolve the valley instead of the steep walls
		return Math.min(
			logLossLogistic({ intercept: v.model.intercept, weights }, v.Xtrain, v.ytrain),
			v.trainLogLoss + 0.06
		);
	});
	const surfCurrent = $derived(shown.twin === 'on' ? { a: v.std[2], b: v.std[3] } : undefined);
	const surfHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.5, 260), 340)));
</script>

<div class="panel sim">
	<p class="scenario">{L.scenario}</p>
	<div class="fields">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
	</div>

	{#if mode === 'manual'}
		<div class="fields">
			<div class="field">
				<span class="label">{L.question}</span>
				<SegmentedControl label={L.questionLabel} options={pickOptions} bind:value={pick} />
				{#if !pick}<span class="hint">{L.pickHint}</span>{/if}
			</div>
		</div>
		<div class="fields">
			<div class="field">
				<span class="label">{L.units}</span>
				<SegmentedControl
					label={L.units}
					options={unitOptions}
					bind:value={units}
					disabled={!pick}
				/>
			</div>
			<div class="field">
				<span class="label">{L.scale}</span>
				<SegmentedControl
					label={L.scale}
					options={scaleOptions}
					bind:value={scale}
					disabled={!pick}
				/>
			</div>
			<div class="field">
				<span class="label">{L.twin}</span>
				<SegmentedControl label={L.twin} options={twinOptions} bind:value={twin} disabled={!pick} />
			</div>
			<div class="field">
				<span class="label">&nbsp;</span>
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
		{#if showingAlg}
			<p class="caption" role="status">{L.stepCaption[stepper.index]}</p>
		{/if}
	{/if}

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart
				label={L.chart}
				height={barHeight}
				margin={{ top: 8, right: 70, bottom: 52, left: 112 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear()
						.domain([-maxAbs * 1.1, maxAbs * 1.1])
						.range([0, innerWidth])}
					{@const y = scaleBand<number>()
						.domain(features.map((_, i) => i))
						.range([0, innerHeight])
						.padding(0.3)}
					<AxisX
						scale={x}
						{innerHeight}
						ticks={5}
						format={(d) => num(d)}
						label={shown.scale === 'raw' ? L.axisRaw : L.axisStd}
						grid
					/>
					<line class="zero" x1={x(0)} x2={x(0)} y1="0" y2={innerHeight} />
					{#each features as f, i (f)}
						{@const w = values[i]}
						{@const top = y(i) ?? 0}
						<rect
							class="bar"
							class:picked={f === pick}
							x={Math.min(x(0), x(w))}
							y={top}
							width={Math.max(1, Math.abs(x(w) - x(0)))}
							height={y.bandwidth()}
						/>
						<text
							class="name"
							class:picked={f === pick}
							x="-8"
							y={top + y.bandwidth() / 2}
							dy="0.35em"
							text-anchor="end"
						>
							{label(f)}
						</text>
						<text class="val tabular" x={innerWidth + 6} y={top + y.bandwidth() / 2} dy="0.35em">
							{num(w)}
						</text>
					{/each}
				{/snippet}
			</Chart>
		</div>

		<div class="readout">
			<dl class="rates tabular">
				<div>
					<dt>{L.acc}</dt>
					<dd>{pct1(v.testAccuracy)}</dd>
				</div>
				<div>
					<dt>{L.ll}</dt>
					<dd>{f4(v.testLogLoss)}</dd>
				</div>
				<div>
					<dt>{L.trainLl}</dt>
					<dd>{f4(v.trainLogLoss)}</dd>
				</div>
			</dl>
			<p class="note">
				{fill(L.vsStart, { acc: pct1(start.testAccuracy), ll: f4(start.testLogLoss) })}
			</p>
			<p class="note">{fill(L.sameModel, { n: nTest, pct: pct1(1 / nTest) })}</p>
			{#if pick}
				<Scoreboard
					metric={L.metric}
					yoursLabel={L.yourPick}
					bestLabel={L.largest}
					matchedText={L.matched}
					yours={absStd[pickIndex]}
					best={absStd[topStd]}
					format={f2}
					higherIsBetter
				/>
			{/if}
		</div>
	</div>

	{#if mode === 'manual' && pick}
		<p class="note reveal">{reveal}</p>
		{#if shown.units === 'eur'}<p class="note">{L.noteUnits}</p>{/if}
	{/if}
	{#if shown.twin === 'on'}
		<p class="note">
			{fill(L.noteTwin, {
				y: num(v.model.weights[2]),
				y0: num(start.model.weights[2]),
				a: num(v.model.weights[3]),
				l0: f4(start.testLogLoss),
				l: f4(startTwin.testLogLoss)
			})}
		</p>
		<div class="surface">
			<h3>{L.surfaceTitle}</h3>
			<Chart
				label={L.surfaceChart}
				height={surfHeight}
				margin={{ top: 10, right: 16, bottom: 44, left: 72 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const xs = scaleLinear().domain(SURF.a).range([0, innerWidth])}
					{@const ys = scaleLinear().domain(SURF.b).range([innerHeight, 0])}
					<LossSurface
						loss={surfLoss}
						xScale={xs}
						yScale={ys}
						{innerWidth}
						{innerHeight}
						levels={14}
						current={surfCurrent}
						describe={(p) => fill(L.surfacePoint, { a: f2(p.a), b: f2(p.b) })}
					/>
					<AxisY
						scale={ys}
						{innerWidth}
						ticks={5}
						format={(d) => fmt(lang, d, 1)}
						label={L.surfaceY}
					/>
					<AxisX
						scale={xs}
						{innerHeight}
						ticks={5}
						format={(d) => fmt(lang, d, 1)}
						label={L.surfaceX}
					/>
				{/snippet}
			</Chart>
			<p class="note">{L.surfaceNote}</p>
		</div>
	{/if}

	{#if mode === 'model'}
		<div class="rank">
			<h3>{L.rankTitle}</h3>
			<div class="scroll">
				<table class="tabular">
					<thead>
						<tr>
							<th scope="col">{L.colFeature}</th>
							<th scope="col" class="r">{L.colRaw}</th>
							<th scope="col" class="r">{L.colStd}</th>
							<th scope="col" class="r">{L.colPerm}</th>
						</tr>
					</thead>
					<tbody>
						{#each features as f, i (f)}
							{@const zero = v.permutation.mean[i] < v.permutation.std[i]}
							<tr>
								<th scope="row">{label(f)}</th>
								<td class="r">{num(v.model.weights[i])} <span class="rk">#{rawRank[i]}</span></td>
								<td class="r">{num(v.std[i])} <span class="rk">#{stdRank[i]}</span></td>
								<td class="r">
									{num(v.permutation.mean[i])}
									<span class="rk">#{permRank[i]}</span>
									{#if zero}<span class="zero-tag">{L.zero}</span>{/if}
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
			<p class="note">{L.rankHeading}</p>
			<p class="note">{L.rankNote}</p>
			{#if codeIdx >= 0 && yearsIdx >= 0}
				<p class="note">
					{fill(L.rankNoise, { c: f2(absStd[codeIdx]), y: f2(absStd[yearsIdx]) })}
				</p>
			{/if}
		</div>
	{/if}
</div>

<PythonPanel code={python({ units: shown.units, twin: shown.twin })} />

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.scenario {
		margin: 0;
	}
	.fields {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 2rem;
		align-items: start;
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
	.hint {
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.controls .buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.caption {
		margin: 0;
		font-weight: 600;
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
	.bar {
		fill: var(--series-2);
	}
	.bar.picked {
		stroke: var(--ink);
		stroke-width: 2;
	}
	.zero {
		stroke: var(--ink-2);
		stroke-width: 1.5;
	}
	.name {
		font-size: 12px;
		fill: var(--ink);
	}
	.name.picked {
		font-weight: 700;
	}
	.val {
		font-size: 12px;
		fill: var(--ink);
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
	}
	.rates {
		display: grid;
		gap: 0.3rem;
		margin: 0;
	}
	.rates div {
		display: flex;
		justify-content: space-between;
		gap: 0.5rem;
		font-size: 0.9rem;
	}
	.rates dt {
		color: var(--ink-2);
	}
	.rates dd {
		margin: 0;
		font-weight: 600;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.reveal {
		color: var(--ink);
		font-size: 0.95rem;
	}
	h3 {
		margin: 0 0 0.25rem;
		font-size: 0.95rem;
	}
	.rank,
	.surface {
		display: grid;
		gap: 0.5rem;
	}
	.scroll {
		overflow-x: auto;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.9rem;
	}
	th,
	td {
		padding: 0.3rem 0.5rem;
		border-bottom: 1px solid var(--axis);
		text-align: left;
	}
	th.r,
	td.r {
		text-align: right;
		white-space: nowrap;
	}
	.rk {
		color: var(--ink-2);
		font-size: 0.8rem;
	}
	.zero-tag {
		color: var(--ink-2);
		font-size: 0.8rem;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
