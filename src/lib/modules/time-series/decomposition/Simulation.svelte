<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { acf, acfBand, decompose, type Decomposition } from '#lib/ml/timeseries.ts';
	import {
		BIKE_SEASON,
		GROWING_SEASON,
		bikeRentals,
		bikeRentalsGrowing,
		bikeTrend,
		growingTrend,
		type MonthPoint
	} from '#lib/data/series.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleY from '#lib/viz/RuleY.svelte';
	import DraggablePoints, { type Point } from '#lib/viz/DraggablePoints.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python, pythonGrowing } from './python.ts';

	const PERIOD = 12;
	const START_YEAR = 2017;
	const N = bikeRentals.length;
	const LAST = N - 1;
	const HALF = PERIOD / 2;
	const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
	const ids = Array.from({ length: N }, (_, i) => i);
	/** Months where the centred moving average exists, so both models can be scored fairly. */
	const scored = ids.filter((i) => i >= HALF && i < N - HALF);
	const mseOf = (r: number[]) => mean(scored.map((i) => r[i] ** 2));
	const sdOf = (r: number[]) => {
		const v = scored.map((i) => r[i]);
		const m = mean(v);
		return Math.sqrt(mean(v.map((x) => (x - m) ** 2)));
	};
	const acf12 = (r: number[]) =>
		acf(
			scored.map((i) => r[i]),
			PERIOD
		)[PERIOD];
	const band = acfBand(scored.length);

	type Example = 'steady' | 'growing';
	type Model = 'add' | 'mult';
	/** One fitted classical decomposition, with everything the panels draw. */
	interface Algo {
		dec: Decomposition;
		/** Trend and season combined (sum or product). */
		fit: number[];
		/** Series − fit, in thousands for both models, so they are scored alike. */
		resid: number[];
		/** Step 2: series − trend (additive) or series ÷ trend − 1 in % (multiplicative). */
		detrended: number[];
		/** The seasonal pattern as drawn: thousands (additive) or % of the trend (multiplicative). */
		pattern: number[];
		mse: number;
		sd: number;
		ac: number;
	}
	function algo(y: number[], model: Model): Algo {
		const mult = model === 'mult';
		const dec = decompose(y, PERIOD, mult ? 'multiplicative' : 'additive');
		const fit = ids.map((i) =>
			mult ? dec.trend[i] * dec.seasonal[i] : dec.trend[i] + dec.seasonal[i]
		);
		const resid = ids.map((i) => y[i] - fit[i]);
		return {
			dec,
			fit,
			resid,
			detrended: ids.map((i) => (mult ? (y[i] / dec.trend[i] - 1) * 100 : y[i] - dec.trend[i])),
			pattern: dec.pattern.map((v) => (mult ? (v - 1) * 100 : v)),
			mse: mseOf(resid),
			sd: sdOf(resid),
			ac: acf12(resid)
		};
	}
	interface World {
		data: MonthPoint[];
		y: number[];
		meanY: number;
		trueTrend: number[];
		/** True season per calendar month: thousands (steady) or % of the trend (growing). */
		trueSeason: number[];
		trueFit: number[];
		algos: Partial<Record<Model, Algo>>;
		/** Value range of the middle panel per model. */
		sDomain: Partial<Record<Model, readonly [number, number]>>;
	}
	function world(
		data: MonthPoint[],
		models: Model[],
		trendAt: (t: number) => number,
		season: number[],
		mult: boolean
	): World {
		const y = data.map((d) => d.y);
		const trueTrend = ids.map(trendAt);
		const algos = Object.fromEntries(models.map((m) => [m, algo(y, m)])) as World['algos'];
		const sDomain = Object.fromEntries(
			models.map((m) => {
				const a = algos[m]!;
				const ext = Math.max(
					...scored.map((i) => Math.abs(a.detrended[i])),
					...(m === 'mult' && mult ? season.map(Math.abs) : [])
				);
				const r = Math.max(30, Math.ceil(ext / 10) * 10);
				return [m, [-r, r] as const];
			})
		) as World['sDomain'];
		return {
			data,
			y,
			meanY: Number(mean(y).toFixed(1)),
			trueTrend,
			trueSeason: season,
			trueFit: ids.map((i) =>
				mult ? trueTrend[i] * (1 + season[i % PERIOD] / 100) : trueTrend[i] + season[i % PERIOD]
			),
			algos,
			sDomain
		};
	}
	const worlds: Record<Example, World> = {
		steady: world(bikeRentals, ['add'], bikeTrend, BIKE_SEASON, false),
		growing: world(bikeRentalsGrowing, ['add', 'mult'], growingTrend, GROWING_SEASON, true)
	};
	/** Scored summer months (June–August) of the first and the last three years. */
	const summer = (from: number, to: number) =>
		scored.filter((i) => [5, 6, 7].includes(i % PERIOD) && i >= from * PERIOD && i < to * PERIOD);
	const summerEarly = summer(0, 3);
	const summerLate = summer(5, 8);

	const X_DOMAIN = [0, LAST] as const;
	const Y_DOMAIN = [0, 110] as const;
	const yearTicks = Array.from({ length: N / PERIOD }, (_, i) => i * PERIOD);
	const monthNames = (lang: 'en' | 'de', style: 'long' | 'short') =>
		Array.from({ length: PERIOD }, (_, m) =>
			new Date(Date.UTC(2017, m, 1)).toLocaleDateString(lang, { month: style, timeZone: 'UTC' })
		);

	const text = {
		en: {
			hint: 'Drag the two handles of the trend line, then the twelve dots in the middle panel (one per calendar month; the pattern repeats every year). With the keyboard: arrow keys, Shift for bigger steps.',
			chartMain:
				'Line chart of monthly bike rentals from 2017 to 2024 with your trend line and your trend plus season.',
			chartSeason: 'Your seasonal pattern: twelve draggable values, one per calendar month.',
			chartResid: 'Bars of the residual: the series minus the trend and the season.',
			pMain: 'Series, trend and season',
			pSeason: 'Seasonal pattern (one value per calendar month)',
			pResid: 'Residual = series − trend − season',
			yMain: 'Rentals (thousands)',
			ySeason: 'Season',
			yResid: 'Residual',
			xAxis: 'Year',
			handle: 'Trend line at {when}: {v} thousand',
			first: 'the first month',
			last: 'the last month',
			seasonDot: 'Seasonal value for {m}: {v}',
			legData: 'bike rentals',
			legTrend: 'trend',
			legSeries: 'trend + season',
			legTrue: 'true parts (synthetic data)',
			legResid: 'residual',
			legUnscored: 'not scored (no moving average)',
			scoreMetric: 'Mean squared residual',
			algoLabel: 'Classical decomposition',
			scoreNote:
				'Both are scored over the months where the moving average exists, i.e. without the first and last 6.',
			sd: 'Residual spread (standard deviation): {v} thousand.',
			ac: 'Residual autocorrelation at lag 12: {r} (noise stays within ±{b}).',
			acBad: 'A yearly pattern is still in the residual: your season or trend is off.',
			acGood: 'No clear yearly pattern left: the residual looks like noise.',
			algoSd: 'Algorithm residual: spread {v} thousand, lag-12 autocorrelation {r}.',
			show: 'Show the true parts',
			stage: [
				'Start: the series. Press the button to take it apart.',
				'Step 1: the trend is a centred 2×12 moving average. The shaded window covers 13 months (the two end months count half); it slides along and its average is the trend.',
				'Step 2: subtract the trend from the series. What is left (detrended) is season plus noise.',
				'Step 3: average the detrended values of each calendar month and centre the twelve averages to sum to 0. That is the seasonal pattern.',
				'Step 4: whatever the trend and the season do not explain is the residual.'
			],
			detrended: 'Detrended series (series − trend), one dot per year and calendar month',
			pattern: 'seasonal pattern',
			note: 'The data is synthetic, so the true trend and season are known; the dashed lines show them.',
			restart: 'Start again',
			notStarted: 'Let the algorithm fit to see its steps.',
			exSteady: 'Steady growth',
			exGrowing: 'Growing season',
			scenarioSteady:
				'A city scheme that grows steadily: the summer swing stays the same size every year.',
			scenarioGrowing:
				'A scheme that expands into new districts: rentals grow about fivefold, and the summer swing grows with them.',
			model: 'Model',
			modelAdd: 'additive (+)',
			modelMult: 'multiplicative (×)',
			hintModel:
				'Under Model you choose whether the season is added to the trend (in thousands) or multiplies it (in % of the trend).',
			pSeasonMult: 'Seasonal pattern (in % of the trend, one value per calendar month)',
			ySeasonMult: 'Season (%)',
			pResidMult: 'Residual = series − trend · (1 + season)',
			seasonDotMult: 'Seasonal value for {m}: {v} % of the trend',
			chartSeasonMult:
				'Your seasonal pattern in percent of the trend: twelve draggable values, one per calendar month.',
			legSeriesMult: 'trend · (1 + season)',
			algoLabelAdd: 'Classical, additive',
			algoLabelMult: 'Classical, multiplicative',
			stageMult: [
				'Step 2: divide the series by the trend. What is left is the season as a factor (times noise), shown here in % above or below the trend.',
				'Step 3: average the ratios of each calendar month and scale the twelve averages so that they average 100 % of the trend. That is the seasonal pattern.',
				'Step 4: the fit is trend × seasonal factor; whatever it does not explain is the residual (shown in thousands, so both models compare).'
			],
			detrendedMult: 'Series ÷ trend, in % above or below it, one dot per year and calendar month',
			summer: 'Mean summer residual (June–August): {a} in 2017–19, {b} in 2022–24.',
			summerBad:
				'The residual is the season itself: upside down in the early years, the right way up in the late ones.',
			summerGood: 'The summers fit at both ends.',
			both: 'Classical decomposition, mean squared residual: additive {a}, multiplicative {b}.',
			noteGrowing:
				'The true model is trend · (1 + season) + noise. statsmodels reports the multiplicative residual as the ratio series ÷ (trend · season); here it is shown as a difference in thousands.'
		},
		de: {
			hint: 'Zieh die beiden Griffe der Trendgeraden und dann die zwölf Punkte im mittleren Diagramm (einer pro Kalendermonat, sie wiederholen sich jedes Jahr). Mit der Tastatur: Pfeiltasten, mit Umschalt größere Schritte.',
			chartMain:
				'Liniendiagramm der monatlichen Fahrradausleihen von 2017 bis 2024 mit deiner Trendgeraden und deinem Trend plus Jahresmuster.',
			chartSeason: 'Dein Jahresmuster: zwölf verschiebbare Werte, einer pro Kalendermonat.',
			chartResid: 'Balken des Rests: die Reihe minus Trend minus Jahresmuster.',
			pMain: 'Reihe, Trend und Jahresmuster',
			pSeason: 'Jahresmuster (ein Wert pro Kalendermonat)',
			pResid: 'Rest = Reihe − Trend − Jahresmuster',
			yMain: 'Ausleihen (Tausend)',
			ySeason: 'Muster',
			yResid: 'Rest',
			xAxis: 'Jahr',
			handle: 'Trendgerade im {when}: {v} Tausend',
			first: 'ersten Monat',
			last: 'letzten Monat',
			seasonDot: 'Jahresmuster-Wert für {m}: {v}',
			legData: 'Fahrradausleihen',
			legTrend: 'Trend',
			legSeries: 'Trend + Jahresmuster',
			legTrue: 'wahre Teile (synthetische Daten)',
			legResid: 'Rest',
			legUnscored: 'nicht gewertet (kein gleitender Durchschnitt)',
			scoreMetric: 'Mittleres quadratisches Residuum',
			algoLabel: 'Klassische Zerlegung',
			scoreNote:
				'Beide werden über die Monate gewertet, für die der gleitende Durchschnitt existiert, also ohne die ersten und letzten 6.',
			sd: 'Streuung des Rests (Standardabweichung): {v} Tausend.',
			ac: 'Autokorrelation des Rests bei Lag 12: {r} (Rauschen bleibt innerhalb von ±{b}).',
			acBad: 'Im Rest steckt noch ein Jahresmuster: Dein Muster oder dein Trend stimmt nicht.',
			acGood: 'Kein klares Jahresmuster mehr: Der Rest sieht wie Rauschen aus.',
			algoSd: 'Rest des Algorithmus: Streuung {v} Tausend, Autokorrelation bei Lag 12 {r}.',
			show: 'Wahre Teile zeigen',
			stage: [
				'Start: die Reihe. Drück den Knopf, um sie auseinanderzunehmen.',
				'Schritt 1: Der Trend ist ein zentrierter gleitender 2×12-Durchschnitt. Das schattierte Fenster umfasst 13 Monate (die beiden Randmonate zählen halb); es wandert weiter, und sein Durchschnitt ist der Trend.',
				'Schritt 2: Zieh den Trend von der Reihe ab. Übrig bleibt die trendbereinigte Reihe: Jahresmuster plus Rauschen.',
				'Schritt 3: Mittle die trendbereinigten Werte jedes Kalendermonats und zentriere die zwölf Mittelwerte auf Summe 0. Das ist das Jahresmuster.',
				'Schritt 4: Was Trend und Jahresmuster nicht erklären, ist der Rest.'
			],
			detrended: 'Trendbereinigte Reihe (Reihe − Trend), ein Punkt je Jahr und Kalendermonat',
			pattern: 'Jahresmuster',
			note: 'Die Daten sind synthetisch, daher sind wahrer Trend und wahres Jahresmuster bekannt; die gestrichelten Linien zeigen sie.',
			restart: 'Neu starten',
			notStarted: 'Lass den Algorithmus anpassen, um seine Schritte zu sehen.',
			exSteady: 'Stetiges Wachstum',
			exGrowing: 'Wachsendes Muster',
			scenarioSteady:
				'Ein städtisches Verleihsystem, das stetig wächst: Der Sommerausschlag ist jedes Jahr gleich groß.',
			scenarioGrowing:
				'Ein System, das in neue Stadtteile expandiert: Die Ausleihen wachsen etwa auf das Fünffache, und der Sommerausschlag wächst mit.',
			model: 'Modell',
			modelAdd: 'additiv (+)',
			modelMult: 'multiplikativ (×)',
			hintModel:
				'Unter Modell wählst du, ob das Jahresmuster zum Trend addiert wird (in Tausend) oder ihn multipliziert (in % des Trends).',
			pSeasonMult: 'Jahresmuster (in % des Trends, ein Wert pro Kalendermonat)',
			ySeasonMult: 'Muster (%)',
			pResidMult: 'Rest = Reihe − Trend · (1 + Jahresmuster)',
			seasonDotMult: 'Jahresmuster-Wert für {m}: {v} % des Trends',
			chartSeasonMult:
				'Dein Jahresmuster in Prozent des Trends: zwölf verschiebbare Werte, einer pro Kalendermonat.',
			legSeriesMult: 'Trend · (1 + Jahresmuster)',
			algoLabelAdd: 'Klassisch, additiv',
			algoLabelMult: 'Klassisch, multiplikativ',
			stageMult: [
				'Schritt 2: Teil die Reihe durch den Trend. Übrig bleibt das Jahresmuster als Faktor (mal Rauschen), hier in % über oder unter dem Trend.',
				'Schritt 3: Mittle die Verhältnisse jedes Kalendermonats und skaliere die zwölf Mittelwerte so, dass sie im Schnitt 100 % des Trends ergeben. Das ist das Jahresmuster.',
				'Schritt 4: Die Anpassung ist Trend × Saisonfaktor; was sie nicht erklärt, ist der Rest (in Tausend gezeigt, damit beide Modelle vergleichbar sind).'
			],
			detrendedMult:
				'Reihe ÷ Trend, in % darüber oder darunter, ein Punkt je Jahr und Kalendermonat',
			summer: 'Mittlerer Rest im Sommer (Juni–August): {a} in 2017–19, {b} in 2022–24.',
			summerBad:
				'Der Rest ist das Jahresmuster selbst: in den frühen Jahren auf dem Kopf, in den späten richtig herum.',
			summerGood: 'Die Sommer passen an beiden Enden.',
			both: 'Klassische Zerlegung, mittleres quadratisches Residuum: additiv {a}, multiplikativ {b}.',
			noteGrowing:
				'Das wahre Modell ist Trend · (1 + Jahresmuster) + Rauschen. statsmodels gibt den multiplikativen Rest als Verhältnis Reihe ÷ (Trend · Muster) aus; hier ist er als Differenz in Tausend gezeigt.'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));

	let mode = $state<'manual' | 'model'>('manual');
	let example = $state<Example>('steady');
	let model = $state<Model>('add');
	const W = $derived(worlds[example]);
	const y = $derived(W.y);
	const mult = $derived(model === 'mult');
	const A = $derived(W.algos[model]!);
	const S_DOMAIN = $derived(W.sDomain[model]!);
	let trendStart = $state(worlds.steady.meanY);
	let trendEnd = $state(worlds.steady.meanY);
	/** Your twelve seasonal values per model: thousands (additive) or % of the trend (multiplicative). */
	let patterns = $state<Record<Model, number[]>>({
		add: Array(PERIOD).fill(0),
		mult: Array(PERIOD).fill(0)
	});
	const pattern = $derived(patterns[model]);
	let showTrue = $state<'on' | 'off'>('off');
	const trueOn = $derived(showTrue === 'on');

	// Algorithm frames: the series, a window sliding along (every 6 months), then steps 2 to 4.
	type Frame = { stage: 0 | 1 | 2 | 3 | 4; at: number };
	const frames: Frame[] = [
		{ stage: 0, at: 0 },
		...[...scored.filter((i) => (i - HALF) % HALF === 0), scored[scored.length - 1]]
			.filter((v, i, a) => a.indexOf(v) === i)
			.map((at) => ({ stage: 1 as const, at })),
		{ stage: 2, at: 0 },
		{ stage: 3, at: 0 },
		{ stage: 4, at: 0 }
	];
	let started = $state(false);
	const stepper = new Stepper({ interval: 220 });
	$effect(() => () => stepper.pause());
	const frame = $derived(started ? frames[stepper.index] : null);
	const stage = $derived(frame?.stage ?? 0);

	function runFit() {
		started = true;
		stepper.load(frames.length);
	}
	function reset() {
		stepper.pause();
		trendStart = W.meanY;
		trendEnd = W.meanY;
		patterns = { add: Array(PERIOD).fill(0), mult: Array(PERIOD).fill(0) };
		started = false;
		stepper.load(0, { play: false });
		showTrue = 'off';
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		model = 'add';
		reset();
	}

	const yourTrend = $derived(ids.map((i) => trendStart + ((trendEnd - trendStart) * i) / LAST));
	const yourFit = $derived(
		ids.map((i) =>
			mult ? yourTrend[i] * (1 + pattern[i % PERIOD] / 100) : yourTrend[i] + pattern[i % PERIOD]
		)
	);
	const yourResid = $derived(ids.map((i) => y[i] - yourFit[i]));
	const yourMse = $derived(mseOf(yourResid));
	const yourSd = $derived(sdOf(yourResid));
	const yourAc = $derived(acf12(yourResid));

	const clamp = (v: number, [lo, hi]: readonly [number, number]) => Math.min(hi, Math.max(lo, v));

	const trendHandles = $derived<Point[]>([
		{ x: 0, y: trendStart },
		{ x: LAST, y: trendEnd }
	]);
	function setTrendHandles(next: Point[]) {
		const a = Math.round(clamp(next[0].y, Y_DOMAIN));
		const b = Math.round(clamp(next[1].y, Y_DOMAIN));
		if (a !== Math.round(trendStart)) trendStart = a;
		if (b !== Math.round(trendEnd)) trendEnd = b;
	}
	const seasonHandles = $derived<Point[]>(pattern.map((v, i) => ({ x: i, y: v })));
	function setSeasonHandles(next: Point[]) {
		patterns[model] = pattern.map((old, i) =>
			next[i].y === old ? old : Math.round(clamp(next[i].y, S_DOMAIN))
		);
	}

	const pts = (vals: number[], upTo = N) =>
		ids.filter((i) => i < upTo && Number.isFinite(vals[i])).map((i) => ({ x: i, y: vals[i] }));
	const seriesPts = $derived(pts(y));

	const algoTrendPts = $derived(
		pts(A.dec.trend, stage === 1 && frame ? frame.at + 1 : stage > 1 ? N : 0)
	);
	/** The true season is only drawn where it is on the same scale as the model's. */
	const trueSeasonShown = $derived(example === 'steady' || mult);

	let boxWidth = $state(0);
	const mainH = $derived(Math.round(Math.min(Math.max(boxWidth * 0.5, 220), 300)));
	const smallH = 140;
	const margin = { top: 8, right: 16, bottom: 26, left: 52 };
	const marginLast = { top: 8, right: 16, bottom: 46, left: 52 };

	const residShown = $derived(mode === 'model' ? A.resid : yourResid);
	const residExtent = $derived(
		Math.max(8, Math.ceil(Math.max(...residShown.filter(Number.isFinite).map(Math.abs)) / 5) * 5)
	);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const exampleOptions = $derived([
		{ value: 'steady' as const, label: L.exSteady },
		{ value: 'growing' as const, label: L.exGrowing }
	]);
	const modelOptions = $derived([
		{ value: 'add' as const, label: L.modelAdd },
		{ value: 'mult' as const, label: L.modelMult }
	]);
	const onOff = $derived([
		{ value: 'on' as const, label: lang === 'de' ? 'an' : 'on' },
		{ value: 'off' as const, label: lang === 'de' ? 'aus' : 'off' }
	]);
	const color = $derived(mode === 'model' ? 'var(--series-2)' : 'var(--series-3)');
	const legendItems = $derived([
		{ label: L.legData, color: 'var(--series-1)' },
		{ label: L.legTrend, color, dashed: true },
		{ label: mult ? L.legSeriesMult : L.legSeries, color },
		...(mode === 'model' && trueOn
			? [{ label: L.legTrue, color: 'var(--ink-2)', dashed: true }]
			: [])
	]);
	const fmt1 = (v: number) => fmt(lang, v, 0);
	const fmtMse = (v: number) => fmt(lang, v, 1);
	const fmtSigned = (v: number) => (v > 0 ? '+' : '') + fmt(lang, v, 1);
	const longNames = $derived(monthNames(lang, 'long'));
	const shortNames = $derived(monthNames(lang, 'short'));
	const yearLabel = (v: number) => String(START_YEAR + Math.round(v / PERIOD));
	const showResid = $derived(mode === 'manual' || stage === 4);
	const stageText = $derived(mult && stage >= 2 ? L.stageMult[stage - 2] : L.stage[stage]);
	const algoLabel = $derived(
		example === 'steady' ? L.algoLabel : mult ? L.algoLabelMult : L.algoLabelAdd
	);
	const residSummer = (r: number[], months: number[]) => mean(months.map((i) => r[i]));
	const summerShown = $derived(
		mode === 'manual' || stage === 4
			? [residSummer(residShown, summerEarly), residSummer(residShown, summerLate)]
			: null
	);
	/** The summers are off when early and late mean residuals differ by more than the noise allows. */
	const summerOff = $derived(summerShown ? Math.abs(summerShown[1] - summerShown[0]) > 6 : false);
	const sdShown = $derived(mode === 'model' ? A.sd : yourSd);
	const acShown = $derived(mode === 'model' ? A.ac : yourAc);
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
		<p class="note scenario">{example === 'growing' ? L.scenarioGrowing : L.scenarioSteady}</p>
	</div>
	<div class="top">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if example === 'growing'}
			<div class="field">
				<span class="label">{L.model}</span>
				<SegmentedControl label={L.model} options={modelOptions} bind:value={model} />
			</div>
		{/if}
	</div>

	{#if mode === 'model'}
		<div class="controls">
			<div class="buttons">
				<Button variant="primary" onclick={runFit}
					>{started ? L.restart : t(lang, 'fit.run')}</Button
				>
			</div>
			<div class="field">
				<span class="label">{L.show}</span>
				<SegmentedControl label={L.show} options={onOff} bind:value={showTrue} />
			</div>
		</div>
		<PlayControls {stepper} />
		<p class="stage" aria-live="polite">{started ? stageText : L.notStarted}</p>
	{:else}
		<p class="hint">{L.hint}{example === 'growing' ? ` ${L.hintModel}` : ''}</p>
	{/if}
	<div class="buttons">
		<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
	</div>

	<div class="main">
		<div class="plot" bind:clientWidth={boxWidth}>
			<p class="ptitle">{L.pMain}</p>
			<Chart label={L.chartMain} height={mainH} {margin}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(X_DOMAIN).range([0, innerWidth])}
					{@const sy = scaleLinear().domain(Y_DOMAIN).range([innerHeight, 0])}
					<AxisY scale={sy} {innerWidth} label={L.yMain} grid ticks={5} format={fmt1} />
					<AxisX
						scale={x}
						{innerHeight}
						tickValues={innerWidth < 380 ? yearTicks.filter((_, i) => i % 2 === 0) : yearTicks}
						format={yearLabel}
					/>
					{#if mode === 'model' && frame?.stage === 1}
						<rect
							class="window"
							x={x(Math.max(0, frame.at - HALF))}
							y={0}
							width={x(Math.min(LAST, frame.at + HALF)) - x(Math.max(0, frame.at - HALF))}
							height={innerHeight}
						/>
					{/if}
					{#if mode === 'model' && trueOn}
						<Line points={pts(W.trueTrend)} xScale={x} yScale={sy} color="var(--ink-2)" dashed />
						<Line points={pts(W.trueFit)} xScale={x} yScale={sy} color="var(--ink-2)" width={1.5} />
					{/if}
					<Line points={seriesPts} xScale={x} yScale={sy} color="var(--series-1)" width={1.5} />
					{#each seriesPts as p (p.x)}
						<circle class="pt" cx={x(p.x)} cy={sy(p.y)} r="2.5" />
					{/each}
					{#if mode === 'manual'}
						<Line points={pts(yourTrend)} xScale={x} yScale={sy} {color} dashed width={2.5} />
						<Line points={pts(yourFit)} xScale={x} yScale={sy} {color} width={2.5} />
						<DraggablePoints
							bind:points={() => trendHandles, setTrendHandles}
							xScale={x}
							yScale={sy}
							{innerWidth}
							{innerHeight}
							stepY={1}
							radius={8}
							{color}
							describe={(p) =>
								fill(L.handle, {
									when: p.x === 0 ? L.first : L.last,
									v: fmt(lang, p.y, 0)
								})}
						/>
					{:else}
						<Line points={algoTrendPts} xScale={x} yScale={sy} {color} dashed width={2.5} />
						{#if stage >= 3}
							<Line points={pts(A.fit)} xScale={x} yScale={sy} {color} width={2.5} />
						{/if}
					{/if}
				{/snippet}
			</Chart>

			<p class="ptitle">
				{mode === 'model' && stage === 2
					? mult
						? L.detrendedMult
						: L.detrended
					: mult
						? L.pSeasonMult
						: L.pSeason}
			</p>
			<Chart label={mult ? L.chartSeasonMult : L.chartSeason} height={smallH + 10} {margin}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear()
						.domain([-0.5, PERIOD - 0.5])
						.range([0, innerWidth])}
					{@const sy = scaleLinear().domain(S_DOMAIN).range([innerHeight, 0])}
					{@const seasonPts = ids.slice(0, PERIOD)}
					<AxisY
						scale={sy}
						{innerWidth}
						label={mult ? L.ySeasonMult : L.ySeason}
						grid
						ticks={3}
						format={fmt1}
					/>
					<AxisX
						scale={x}
						{innerHeight}
						tickValues={seasonPts}
						format={(v) => (innerWidth < 380 ? shortNames[v][0] : shortNames[v])}
					/>
					<RuleY value={0} yScale={sy} {innerWidth} />
					{#if mode === 'model' && trueOn && trueSeasonShown}
						<Line
							points={seasonPts.map((m) => ({ x: m, y: W.trueSeason[m] }))}
							xScale={x}
							yScale={sy}
							color="var(--ink-2)"
							dashed
						/>
					{/if}
					{#if mode === 'manual'}
						<Line points={seasonHandles} xScale={x} yScale={sy} {color} width={2.5} />
						<DraggablePoints
							bind:points={() => seasonHandles, setSeasonHandles}
							xScale={x}
							yScale={sy}
							{innerWidth}
							{innerHeight}
							stepY={1}
							radius={7}
							{color}
							describe={(p) =>
								fill(mult ? L.seasonDotMult : L.seasonDot, {
									m: longNames[p.x],
									v: fmt(lang, p.y, 0)
								})}
						/>
					{:else if stage >= 2}
						{#each scored as i (i)}
							<circle class="pt" cx={x(i % PERIOD)} cy={sy(A.detrended[i])} r="2.5" />
						{/each}
						{#if stage >= 3}
							<Line
								points={A.pattern.map((v, m) => ({ x: m, y: v }))}
								xScale={x}
								yScale={sy}
								{color}
								width={2.5}
							/>
							{#each A.pattern as v, m (m)}
								<circle class="pat" cx={x(m)} cy={sy(v)} r="5" />
							{/each}
						{/if}
					{/if}
				{/snippet}
			</Chart>

			<p class="ptitle">{mult ? L.pResidMult : L.pResid}</p>
			<Chart label={L.chartResid} height={smallH + 20} margin={marginLast}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const x = scaleLinear().domain(X_DOMAIN).range([0, innerWidth])}
					{@const sy = scaleLinear().domain([-residExtent, residExtent]).range([innerHeight, 0])}
					{@const bw = Math.max(1, innerWidth / N - 1)}
					<AxisY scale={sy} {innerWidth} label={L.yResid} grid ticks={3} format={fmt1} />
					<AxisX
						scale={x}
						{innerHeight}
						tickValues={innerWidth < 380 ? yearTicks.filter((_, i) => i % 2 === 0) : yearTicks}
						format={yearLabel}
						label={L.xAxis}
					/>
					<rect class="unscored" x={0} y={0} width={x(HALF - 0.5)} height={innerHeight} />
					<rect
						class="unscored"
						x={x(LAST - HALF + 0.5)}
						y={0}
						width={innerWidth - x(LAST - HALF + 0.5)}
						height={innerHeight}
					/>
					<RuleY value={0} yScale={sy} {innerWidth} />
					{#if showResid}
						{#each ids as i (i)}
							{#if Number.isFinite(residShown[i])}
								<rect
									class="bar"
									class:model={mode === 'model'}
									x={x(i) - bw / 2}
									y={Math.min(sy(0), sy(residShown[i]))}
									width={bw}
									height={Math.abs(sy(residShown[i]) - sy(0))}
								/>
							{/if}
						{/each}
					{/if}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
			{#if mode === 'model' && trueOn}
				<p class="note">{L.note}{example === 'growing' ? ` ${L.noteGrowing}` : ''}</p>
			{/if}
		</div>

		<div class="readout">
			<Scoreboard
				metric={L.scoreMetric}
				yours={yourMse}
				best={A.mse}
				bestLabel={algoLabel}
				format={fmtMse}
			/>
			<p class="note">{L.scoreNote}</p>
			{#if mode === 'manual'}
				<p class="eq tabular">{fill(L.sd, { v: fmt(lang, yourSd, 1) })}</p>
				<p class="note">
					{fill(L.ac, { r: fmt(lang, yourAc, 2), b: fmt(lang, band, 2) })}
					<strong>{Math.abs(yourAc) > band ? L.acBad : L.acGood}</strong>
				</p>
			{:else if stage === 4}
				<p class="note">{fill(L.algoSd, { v: fmt(lang, sdShown, 1), r: fmt(lang, acShown, 2) })}</p>
			{/if}
			{#if example === 'growing'}
				{#if summerShown}
					<p class="note">
						{fill(L.summer, { a: fmtSigned(summerShown[0]), b: fmtSigned(summerShown[1]) })}
						<strong>{summerOff ? L.summerBad : L.summerGood}</strong>
					</p>
				{/if}
				{#if mode === 'model' && stage === 4}
					<p class="note">
						{fill(L.both, { a: fmtMse(W.algos.add!.mse), b: fmtMse(W.algos.mult!.mse) })}
					</p>
				{/if}
			{/if}
		</div>
	</div>
</div>

{#if example === 'growing'}
	<PythonPanel
		code={pythonGrowing({
			y,
			startYear: START_YEAR,
			trendStart,
			trendEnd,
			pattern,
			model: mult ? 'multiplicative' : 'additive'
		})}
	/>
{:else}
	<PythonPanel code={python({ y, startYear: START_YEAR, trendStart, trendEnd, pattern })} />
{/if}

<style>
	.sim {
		margin: 1.5rem 0;
		display: grid;
		gap: 1rem;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.top {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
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
		grid-template-columns: minmax(0, 1.8fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.hint,
	.stage {
		margin: 0;
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.stage {
		min-height: 3.2em;
	}
	.ptitle {
		margin: 0.5rem 0 0;
		font-size: 0.85rem;
		font-weight: 600;
		color: var(--ink-2);
	}
	.pt {
		fill: var(--series-1);
		stroke: var(--surface);
		stroke-width: 1;
	}
	.window {
		fill: color-mix(in srgb, var(--series-2) 14%, transparent);
		stroke: color-mix(in srgb, var(--series-2) 50%, transparent);
	}
	.unscored {
		fill: var(--grid);
		opacity: 0.6;
	}
	.bar {
		fill: color-mix(in srgb, var(--series-3) 75%, transparent);
	}
	.bar.model {
		fill: color-mix(in srgb, var(--series-2) 75%, transparent);
	}
	.pat {
		fill: var(--series-2);
		stroke: var(--surface);
		stroke-width: 1.5;
	}
	.readout {
		position: sticky;
		top: 1rem;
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
	.note strong {
		color: var(--ink);
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
		.readout {
			position: static;
		}
	}
</style>
