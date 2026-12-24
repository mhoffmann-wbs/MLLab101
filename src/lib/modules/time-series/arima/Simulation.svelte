<script lang="ts">
	import { scaleLinear } from 'd3';
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { lakeLevel, LAKE_TRUTH, parcelShipments, PARCEL_TRUTH } from '#lib/data/series.ts';
	import { acf, acfBand, difference, mae, pacf } from '#lib/ml/timeseries.ts';
	import {
		arimaBic,
		arimaForecast,
		arimaResiduals,
		arimaSearch,
		fitArima,
		type ArimaModel
	} from '#lib/ml/arima.ts';
	import Chart from '#lib/viz/Chart.svelte';
	import AxisX from '#lib/viz/AxisX.svelte';
	import AxisY from '#lib/viz/AxisY.svelte';
	import Line from '#lib/viz/Line.svelte';
	import RuleX from '#lib/viz/RuleX.svelte';
	import Legend from '#lib/viz/Legend.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import Stems from './Stems.svelte';
	import { python, type Example } from './python.ts';

	const TRAIN_N = 160;
	const H = 20;
	const P_MAX = 3;
	const Q_MAX = 2;
	const LAGS = 20;
	/** Every model of a comparison is conditioned on the first P_MAX values, so the scores are comparable. */
	const COND = P_MAX;
	const CELLS = (P_MAX + 1) * (Q_MAX + 1);
	const FROM_DAY = 100;

	interface World {
		series: number[];
		/** The d the series was generated with; the true coefficients apply only there. */
		truth: { d: number; c: number; phi: number[]; theta: number[] };
		/** Decimals of the plotted (differenced) series. */
		dec: number;
	}
	const WORLDS: Record<Example, World> = {
		lake: { series: lakeLevel, truth: { d: 1, theta: [], ...LAKE_TRUTH }, dec: 1 },
		parcels: { series: parcelShipments, truth: { d: 0, phi: [], ...PARCEL_TRUTH }, dec: 0 }
	};

	type Crit = 'bic' | 'aic';
	interface Row {
		model: ArimaModel;
		aic: number;
		bic: number;
	}

	const cache: Record<string, Row[]> = {};
	/** All (p, q) models for this example and d in grid order (p outer, q inner). */
	function searchRows(ex: Example, d: number): Row[] {
		const key = `${ex}:${d}`;
		let rows = cache[key];
		if (!rows) {
			rows = arimaSearch(WORLDS[ex].series.slice(0, TRAIN_N), d, {
				pMax: P_MAX,
				qMax: Q_MAX
			}).sort((a, b) => a.model.p * 3 + a.model.q - (b.model.p * 3 + b.model.q));
			cache[key] = rows;
		}
		return rows;
	}
	const bestOf = (rows: Row[], crit: Crit): Row | null =>
		rows.reduce<Row | null>((b, r) => (b === null || r[crit] < b[crit] ? r : b), null);
	const name = (m: { p: number; d: number; q: number }) => `ARIMA(${m.p},${m.d},${m.q})`;

	const text = {
		en: {
			exLake: 'Lake level',
			exParcels: 'Parcels (MA)',
			scenarioLake: '180 days of a lake’s water level, which wanders.',
			scenarioParcels:
				'180 days of parcels shipped by a depot. A surprise carries over to the next day, then it is gone.',
			unit: 'cm',
			stepD: '1. How often to difference (d)',
			stepP: '2. Autoregressive order (p)',
			stepQ: 'Moving-average order (q)',
			crit: 'Criterion',
			dOpt: 'd = {d}',
			hint: 'Read the two charts above: where does the PACF stop (p) and where does the ACF stop (q)?',
			seriesTitle: 'Lake level after d = {d} difference(s), training days',
			seriesTitle0: 'Lake level (cm), training days',
			seriesChart: 'Line chart of the lake level after {d} differences over the 160 training days.',
			acfTitle: 'ACF',
			pacfTitle: 'PACF',
			acfChart: 'Stem chart of the autocorrelation at lags 1 to 20 with its confidence band.',
			pacfChart:
				'Stem chart of the partial autocorrelation at lags 1 to 20 with its confidence band.',
			resTitle: 'ACF of your residuals',
			resChart:
				'Stem chart of the autocorrelation of your model’s residuals at lags 1 to 20 with its confidence band.',
			lag: 'lag (days)',
			band: 'Grey band: ±1.96/√n. Filled stems lie outside it.',
			day: 'day',
			level: 'level (cm)',
			fcChart:
				'Line chart of the lake level from day 100 to 180. The last 20 days are held out; the forecast of the model starts at day 160.',
			legTruth: 'lake level',
			legYours: 'your forecast',
			legModel: 'algorithm',
			legTrain: 'fitted on days 1–160',
			split: 'held out',
			noteD0:
				'The ACF of the level is {a1} at lag 1 and still {a5} at lag 5: it hardly falls, because the level wanders instead of returning to a mean. Difference it.',
			noteD1:
				'After one difference the ACF falls away ({a1} at lag 1) and the PACF cuts off after lag 2 ({p1}, {p2}, then inside the band): that points to an AR(2).',
			noteD2:
				'The ACF at lag 1 is {a1}, strongly negative: the series was already stationary after one difference, so a second difference only adds noise. Go back to d = 1.',
			sameD:
				'BIC is only comparable between models with the same d, so the bar compares you with the best model for d = {d}.',
			metricBic: 'BIC (lower is better)',
			bestFor: 'Best for d = {d}: {m}',
			bestFound: 'Algorithm: {m}',
			coefTitle: 'Coefficients (fitted on days 1–160)',
			coef: 'Coefficient',
			fitted: 'Fitted',
			truth: 'True',
			mae: 'Test MAE over the last 20 days',
			maeYours: 'yours {a} {u}',
			maeBest: '· best {b} {u}',
			maeAlgo: 'algorithm {a} {u} · yours {b} {u}',
			resCount:
				'{k} of {n} residual autocorrelations lie outside the band (about 1 is expected by chance).',
			resOk: 'Your residuals look like white noise: the model has taken out the structure.',
			resBad: 'Structure is left in the residuals: another term would help.',
			truthNote: 'The “true” values are the ones the series was generated with, for d = 1.',
			run: 'Search all orders',
			again: 'Search again',
			cur: 'Now fitting {m}',
			heatLabel: 'Grid of the criterion for each combination of p and q for d = {d}',
			heatTitle: 'Search for d = {d} ({c}, lower is better)',
			pHead: 'p ＼ q',
			qHead: 'q = {q}',
			pRow: 'p = {p}',
			cellLabel: '{m}: {v}',
			hidden: 'not fitted yet',
			bestSoFar: 'Best so far: {m} ({c} {v})',
			bestEnd: 'Best: {m} ({c} {v}). Yours: {y}.',
			aicNote:
				'AIC punishes extra terms less than BIC, so it may pick a larger model with almost the same fit.',
			pending: 'Run the search to see the forecast of the best model.'
		},
		de: {
			exLake: 'Seepegel',
			exParcels: 'Pakete (MA)',
			scenarioLake: '180 Tage Wasserstand eines Sees, der wandert.',
			scenarioParcels:
				'180 Tage versandte Pakete eines Depots. Eine Überraschung wirkt am nächsten Tag nach, dann ist sie vorbei.',
			unit: 'cm',
			stepD: '1. Wie oft differenzieren (d)',
			stepP: '2. Autoregressive Ordnung (p)',
			stepQ: 'Moving-Average-Ordnung (q)',
			crit: 'Kriterium',
			dOpt: 'd = {d}',
			hint: 'Lies die beiden Diagramme oben ab: Wo bricht die PACF ab (p) und wo die ACF (q)?',
			seriesTitle: 'Seepegel nach d = {d} Differenz(en), Trainingstage',
			seriesTitle0: 'Seepegel (cm), Trainingstage',
			seriesChart: 'Liniendiagramm des Seepegels nach {d} Differenzen über die 160 Trainingstage.',
			acfTitle: 'ACF',
			pacfTitle: 'PACF',
			acfChart:
				'Stängeldiagramm der Autokorrelation bei den Lags 1 bis 20 mit ihrem Konfidenzband.',
			pacfChart:
				'Stängeldiagramm der partiellen Autokorrelation bei den Lags 1 bis 20 mit ihrem Konfidenzband.',
			resTitle: 'ACF deiner Residuen',
			resChart:
				'Stängeldiagramm der Autokorrelation der Residuen deines Modells bei den Lags 1 bis 20 mit ihrem Konfidenzband.',
			lag: 'Lag (Tage)',
			band: 'Graues Band: ±1,96/√n. Gefüllte Stängel liegen außerhalb.',
			day: 'Tag',
			level: 'Pegel (cm)',
			fcChart:
				'Liniendiagramm des Seepegels von Tag 100 bis 180. Die letzten 20 Tage sind zurückgehalten; die Prognose des Modells beginnt bei Tag 160.',
			legTruth: 'Seepegel',
			legYours: 'deine Prognose',
			legModel: 'Algorithmus',
			legTrain: 'angepasst auf Tag 1–160',
			split: 'zurückgehalten',
			noteD0:
				'Die ACF des Pegels beträgt {a1} bei Lag 1 und bei Lag 5 immer noch {a5}: Sie fällt kaum, weil der Pegel wandert, statt zu einem Mittelwert zurückzukehren. Differenziere ihn.',
			noteD1:
				'Nach einer Differenz fällt die ACF ab ({a1} bei Lag 1) und die PACF bricht nach Lag 2 ab ({p1}, {p2}, dann innerhalb des Bandes): Das spricht für ein AR(2).',
			noteD2:
				'Die ACF bei Lag 1 ist {a1}, stark negativ: Die Reihe war nach einer Differenz schon stationär, eine zweite Differenz fügt nur Rauschen hinzu. Geh zurück zu d = 1.',
			sameD:
				'Das BIC ist nur zwischen Modellen mit gleichem d vergleichbar, deshalb vergleicht der Balken dich mit dem besten Modell für d = {d}.',
			metricBic: 'BIC (kleiner ist besser)',
			bestFor: 'Bestes für d = {d}: {m}',
			bestFound: 'Algorithmus: {m}',
			coefTitle: 'Koeffizienten (angepasst auf Tag 1–160)',
			coef: 'Koeffizient',
			fitted: 'Angepasst',
			truth: 'Wahr',
			mae: 'Test-MAE über die letzten 20 Tage',
			maeYours: 'deins {a} {u}',
			maeBest: '· bestes {b} {u}',
			maeAlgo: 'Algorithmus {a} {u} · deins {b} {u}',
			resCount:
				'{k} von {n} Residuen-Autokorrelationen liegen außerhalb des Bandes (etwa 1 ist zufällig zu erwarten).',
			resOk:
				'Deine Residuen sehen aus wie weißes Rauschen: Das Modell hat die Struktur herausgenommen.',
			resBad: 'In den Residuen steckt noch Struktur: Ein weiterer Term würde helfen.',
			truthNote: 'Die „wahren“ Werte sind die, mit denen die Reihe erzeugt wurde, für d = 1.',
			run: 'Alle Ordnungen durchsuchen',
			again: 'Noch einmal suchen',
			cur: 'Passe gerade an: {m}',
			heatLabel: 'Raster des Kriteriums für jede Kombination von p und q bei d = {d}',
			heatTitle: 'Suche für d = {d} ({c}, kleiner ist besser)',
			pHead: 'p ＼ q',
			qHead: 'q = {q}',
			pRow: 'p = {p}',
			cellLabel: '{m}: {v}',
			hidden: 'noch nicht angepasst',
			bestSoFar: 'Bisher am besten: {m} ({c} {v})',
			bestEnd: 'Bestes: {m} ({c} {v}). Deins: {y}.',
			aicNote:
				'Das AIC bestraft zusätzliche Terme weniger als das BIC, deshalb wählt es evtl. ein größeres Modell mit fast gleicher Anpassung.',
			pending: 'Starte die Suche, um die Prognose des besten Modells zu sehen.'
		}
	};

	/** What changes for the parcel example. */
	const parcelText: Record<'en' | 'de', Partial<(typeof text)['en']>> = {
		en: {
			unit: 'parcels',
			seriesTitle: 'Parcels after d = {d} difference(s), training days',
			seriesTitle0: 'Parcels shipped per day, training days',
			seriesChart:
				'Line chart of the parcels shipped after {d} differences over the 160 training days.',
			level: 'parcels per day',
			fcChart:
				'Line chart of the parcels shipped from day 100 to 180. The last 20 days are held out; the forecast of the model starts at day 160.',
			legTruth: 'parcels shipped',
			noteD0:
				'The ACF is {a1} at lag 1 and then stays inside the band ({a2} at lag 2): it cuts off after lag 1. The PACF fades out instead ({p1}, {p2}, {p3}, then inside). That points to an MA(1). The series returns to its mean, so d = 0 is enough.',
			noteD1:
				'After one difference the ACF at lag 1 is {a1}, close to −0.5 or below: the sign of over-differencing. The shipments already returned to their mean; a difference only adds noise. Go back to d = 0.',
			noteD2:
				'The ACF at lag 1 is {a1}: two differences make the over-differencing worse. Go back to d = 0.',
			truthNote: 'The “true” values are the ones the series was generated with, for d = 0.'
		},
		de: {
			unit: 'Pakete',
			seriesTitle: 'Pakete nach d = {d} Differenz(en), Trainingstage',
			seriesTitle0: 'Versandte Pakete pro Tag, Trainingstage',
			seriesChart:
				'Liniendiagramm der versandten Pakete nach {d} Differenzen über die 160 Trainingstage.',
			level: 'Pakete pro Tag',
			fcChart:
				'Liniendiagramm der versandten Pakete von Tag 100 bis 180. Die letzten 20 Tage sind zurückgehalten; die Prognose des Modells beginnt bei Tag 160.',
			legTruth: 'versandte Pakete',
			noteD0:
				'Die ACF beträgt {a1} bei Lag 1 und bleibt danach im Band ({a2} bei Lag 2): Sie bricht nach Lag 1 ab. Die PACF klingt dagegen aus ({p1}, {p2}, {p3}, dann innerhalb). Das spricht für ein MA(1). Die Reihe kehrt zu ihrem Mittelwert zurück, also genügt d = 0.',
			noteD1:
				'Nach einer Differenz ist die ACF bei Lag 1 {a1}, nahe −0,5 oder darunter: das Zeichen für Überdifferenzierung. Die Versandmengen kehrten schon zu ihrem Mittelwert zurück; eine Differenz fügt nur Rauschen hinzu. Geh zurück zu d = 0.',
			noteD2:
				'Die ACF bei Lag 1 ist {a1}: Zwei Differenzen verstärken die Überdifferenzierung. Geh zurück zu d = 0.',
			truthNote: 'Die „wahren“ Werte sind die, mit denen die Reihe erzeugt wurde, für d = 0.'
		}
	};

	const lang = $derived(currentLang());
	let example = $state<Example>('lake');
	const world = $derived(WORLDS[example]);
	const train = $derived(world.series.slice(0, TRAIN_N));
	const test = $derived(world.series.slice(TRAIN_N));
	const maeOf = (m: ArimaModel) => mae(test, arimaForecast(m, train, H));
	const L = $derived(example === 'parcels' ? { ...text[lang], ...parcelText[lang] } : text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const f1 = (v: number) => fmt(lang, v, 1);
	const f2 = (v: number) => fmt(lang, v, 2);
	const f3 = (v: number) => fmt(lang, v, 3);

	const START = { d: 0, p: 1, q: 0 };
	let mode = $state<'manual' | 'model'>('manual');
	let d = $state(START.d);
	let p = $state(START.p);
	let q = $state(START.q);
	let crit = $state<Crit>('bic');
	let ran = $state(false);
	let ranD = $state(0);
	const stepper = new Stepper({ interval: 450 });
	$effect(() => () => stepper.pause());

	// Step 1: the differenced series and its (partial) autocorrelations
	const w = $derived(difference(train, d));
	const band = $derived(acfBand(w.length));
	const acfs = $derived(acf(w, LAGS).slice(1));
	const pacfs = $derived(pacf(w, LAGS).slice(1));

	// Step 2: your model, conditioned like the search
	const yours = $derived(fitArima(train, { p, d, q }, COND));
	const yourBic = $derived(arimaBic(yours, train, COND));
	const yourScore = $derived(
		crit === 'aic' && mode === 'model'
			? searchRows(example, d).find((r) => r.model.p === p && r.model.q === q)!.aic
			: yourBic
	);
	const yourForecast = $derived(arimaForecast(yours, train, H));
	const yourMae = $derived(mae(test, yourForecast));
	const resid = $derived(arimaResiduals(yours, train, COND).slice(COND));
	const residAcf = $derived(acf(resid, LAGS).slice(1));
	const residBand = $derived(acfBand(resid.length));
	const residOut = $derived(residAcf.filter((v) => Math.abs(v) > residBand).length);
	/** White noise: at most 2 of 20 stems outside by chance, but none at the first two lags. */
	const residOk = $derived(
		residOut <= 2 && residAcf.slice(0, 2).every((v) => Math.abs(v) <= residBand)
	);

	const rows = $derived(searchRows(example, d));
	const bestBic = $derived(bestOf(rows, 'bic'));

	// Algorithm: the search fills the grid cell by cell (p outer, q inner)
	const revealed = $derived(mode === 'model' && ran && ranD === d ? stepper.index : 0);
	const done = $derived(revealed >= CELLS);
	const bestShown = $derived(bestOf(rows.slice(0, revealed), crit));
	const bestAll = $derived(bestOf(rows, crit));
	const validScores = $derived(rows.map((r) => r[crit]));
	const lo = $derived(Math.min(...validScores));
	const mix = (v: number) => 8 + 47 * (1 - Math.min(1, Math.max(0, (v - lo) / 30)));

	function runSearch() {
		ranD = d;
		ran = true;
		stepper.load(CELLS + 1);
	}
	function reset() {
		stepper.pause();
		stepper.load(0, { play: false });
		d = START.d;
		p = START.p;
		q = START.q;
		crit = 'bic';
		ran = false;
	}
	function setExample(next: Example) {
		if (next === example) return;
		example = next;
		reset();
	}
	// Which model's forecast and coefficients are on display
	const shownModel = $derived<ArimaModel | null>(
		mode === 'manual' ? yours : (bestShown?.model ?? null)
	);
	const shownForecast = $derived(
		mode === 'manual' ? yourForecast : shownModel ? arimaForecast(shownModel, train, H) : null
	);
	const shownMae = $derived(shownModel ? maeOf(shownModel) : null);

	// Scoreboard
	const sbBest = $derived(
		mode === 'manual' ? (bestBic?.bic ?? null) : done ? (bestAll?.[crit] ?? null) : null
	);
	const bestModelName = $derived(
		mode === 'manual' ? (bestBic ? name(bestBic.model) : '') : bestAll ? name(bestAll.model) : ''
	);
	const bestLabel = $derived(
		mode === 'manual'
			? fill(L.bestFor, { d, m: bestModelName })
			: done
				? fill(L.bestFound, { m: bestModelName })
				: t(lang, 'fit.model')
	);
	const bestMae = $derived(bestBic ? maeOf(bestBic.model) : null);
	const maeText = $derived(
		mode === 'manual'
			? [
					fill(L.maeYours, { a: f2(yourMae), u: L.unit }),
					...(bestMae !== null ? [fill(L.maeBest, { b: f2(bestMae), u: L.unit })] : [])
				].join(' ')
			: fill(L.maeAlgo, { a: f2(shownMae ?? 0), b: f2(yourMae), u: L.unit })
	);

	const noteD = $derived.by(() => {
		const vars = {
			a1: f2(acfs[0]),
			a2: f2(acfs[1]),
			a5: f2(acfs[4]),
			p1: f2(pacfs[0]),
			p2: f2(pacfs[1]),
			p3: f2(pacfs[2])
		};
		return fill(d === 0 ? L.noteD0 : d === 1 ? L.noteD1 : L.noteD2, vars);
	});

	let boxWidth = $state(0);
	const chartHeight = $derived(Math.round(Math.min(Math.max(boxWidth * 0.55, 230), 320)));

	const exampleOptions = $derived([
		{ value: 'lake' as const, label: L.exLake },
		{ value: 'parcels' as const, label: L.exParcels }
	]);
	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const dOptions = $derived([0, 1, 2].map((v) => ({ value: v, label: fill(L.dOpt, { d: v }) })));
	const pOptions = [0, 1, 2, 3].map((v) => ({ value: v, label: String(v) }));
	const qOptions = [0, 1, 2].map((v) => ({ value: v, label: String(v) }));
	const critOptions = [
		{ value: 'bic' as const, label: 'BIC' },
		{ value: 'aic' as const, label: 'AIC' }
	];

	const legendItems = $derived([
		{ label: L.legTruth, color: 'var(--series-1)' },
		...(mode === 'manual'
			? [{ label: L.legYours, color: 'var(--series-3)' }]
			: [
					{ label: L.legYours, color: 'var(--series-3)', dashed: true },
					...(shownForecast ? [{ label: L.legModel, color: 'var(--series-2)' }] : [])
				])
	]);

	/** Rows of the coefficient table: fitted and (for d = 1) the true value. */
	const coefRows = $derived.by(() => {
		const m = shownModel;
		if (!m) return [];
		const truth = world.truth;
		const truthOn = m.d === truth.d;
		const out: { key: string; fitted: number; truth: string }[] = [];
		const tv = (v: number | undefined) => (truthOn ? f3(v ?? 0) : '–');
		m.phi.forEach((v, i) => out.push({ key: `φ${i + 1}`, fitted: v, truth: tv(truth.phi[i]) }));
		m.theta.forEach((v, i) => out.push({ key: `θ${i + 1}`, fitted: v, truth: tv(truth.theta[i]) }));
		out.push({ key: 'c', fitted: m.c, truth: tv(truth.c) });
		return out;
	});

	const dayLine = (vals: number[], from: number) => vals.map((v, i) => ({ x: from + i, y: v }));
</script>

{#snippet coefTable()}
	{#if shownModel}
		<table class="coefs tabular" aria-label={L.coefTitle}>
			<caption>{L.coefTitle} · {name(shownModel)}</caption>
			<thead>
				<tr
					><th scope="col">{L.coef}</th><th scope="col">{L.fitted}</th><th scope="col">{L.truth}</th
					></tr
				>
			</thead>
			<tbody>
				{#each coefRows as r (r.key)}
					<tr><th scope="row">{r.key}</th><td>{f3(r.fitted)}</td><td>{r.truth}</td></tr>
				{/each}
			</tbody>
		</table>
		{#if shownModel.d === world.truth.d}<p class="note">{L.truthNote}</p>{/if}
	{/if}
{/snippet}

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
		<p class="note scenario">
			{example === 'parcels' ? L.scenarioParcels : L.scenarioLake}
		</p>
	</div>
	<div class="field">
		<span class="label">{t(lang, 'fit.mode')}</span>
		<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
	</div>

	<div class="controls">
		<div class="field">
			<span class="label">{L.stepD}</span>
			<SegmentedControl label={L.stepD} options={dOptions} bind:value={d} />
		</div>
		{#if mode === 'manual'}
			<div class="field">
				<span class="label">{L.stepP}</span>
				<SegmentedControl label={L.stepP} options={pOptions} bind:value={p} />
			</div>
			<div class="field">
				<span class="label">{L.stepQ}</span>
				<SegmentedControl label={L.stepQ} options={qOptions} bind:value={q} />
			</div>
		{:else}
			<div class="field">
				<span class="label">{L.crit}</span>
				<SegmentedControl label={L.crit} options={critOptions} bind:value={crit} />
			</div>
		{/if}
	</div>
	{#if mode === 'model'}
		<div class="buttons">
			<Button variant="primary" onclick={runSearch}>{ran ? L.again : L.run}</Button>
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
		<PlayControls {stepper} />
	{:else}
		<div class="buttons">
			<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
		</div>
	{/if}
	{#if mode === 'manual'}
		<div class="plot" bind:clientWidth={boxWidth}>
			<p class="title">{d === 0 ? L.seriesTitle0 : fill(L.seriesTitle, { d })}</p>
			<Chart
				label={fill(L.seriesChart, { d })}
				height={150}
				margin={{ top: 8, right: 12, bottom: 38, left: 52 }}
			>
				{#snippet children({ innerWidth, innerHeight })}
					{@const lo0 = Math.min(...w)}
					{@const hi0 = Math.max(...w)}
					{@const pad = (hi0 - lo0) * 0.08}
					{@const x = scaleLinear()
						.domain([d + 1, TRAIN_N])
						.range([0, innerWidth])}
					{@const y = scaleLinear()
						.domain([lo0 - pad, hi0 + pad])
						.range([innerHeight, 0])}
					<AxisY scale={y} {innerWidth} ticks={4} grid format={(v) => fmt(lang, v, world.dec)} />
					<AxisX scale={x} {innerHeight} ticks={8} label={L.day} format={(v) => String(v)} />
					<Line points={dayLine(w, d + 1)} xScale={x} yScale={y} color="var(--series-1)" />
				{/snippet}
			</Chart>
		</div>
		<p class="note strong">{noteD}</p>
		<div class="pair">
			<Stems
				values={acfs}
				{band}
				label={L.acfChart}
				title={L.acfTitle}
				lagLabel={L.lag}
				color="var(--series-1)"
			/>
			<Stems
				values={pacfs}
				{band}
				label={L.pacfChart}
				title={L.pacfTitle}
				lagLabel={L.lag}
				color="var(--series-1)"
			/>
		</div>
		<p class="note">{L.hint} {L.band}</p>
	{/if}

	<div class="main">
		{#if mode === 'model'}
			<div class="plot heatbox">
				<p class="title">{fill(L.heatTitle, { d, c: crit.toUpperCase() })}</p>
				{#if ran && ranD === d && !done && revealed > 0}
					<p class="note strong">{fill(L.cur, { m: name(rows[revealed - 1].model) })}</p>
				{/if}
				<table class="heat tabular" aria-label={fill(L.heatLabel, { d })}>
					<thead>
						<tr>
							<th scope="col" class="corner">{L.pHead}</th>
							{#each qOptions as o (o.value)}
								<th scope="col">{fill(L.qHead, { q: o.value })}</th>
							{/each}
						</tr>
					</thead>
					<tbody>
						{#each pOptions as po (po.value)}
							<tr>
								<th scope="row">{fill(L.pRow, { p: po.value })}</th>
								{#each qOptions as qo (qo.value)}
									{@const i = po.value * (Q_MAX + 1) + qo.value}
									{@const r = rows[i]}
									{@const open = i < revealed}
									{@const isBest = done && bestAll === r}
									<td
										class="cell"
										class:open
										class:best={isBest}
										class:yours={po.value === p && qo.value === q}
										class:current={ran && !done && i === revealed - 1}
										style={open
											? `background: color-mix(in srgb, var(--series-1) ${mix(r[crit])}%, var(--surface))`
											: ''}
										aria-label={fill(L.cellLabel, {
											m: name(r.model),
											v: open ? f1(r[crit]) : L.hidden
										})}
									>
										{#if !open}?{:else}{f1(r[crit])}{isBest ? ' ★' : ''}{/if}
									</td>
								{/each}
							</tr>
						{/each}
					</tbody>
				</table>
				{#if ran && ranD === d && revealed > 0}
					<p class="note">
						{#if done && bestAll}
							{fill(L.bestEnd, {
								m: name(bestAll.model),
								c: crit.toUpperCase(),
								v: f1(bestAll[crit]),
								y: f1(yourScore)
							})}
						{:else if bestShown}
							{fill(L.bestSoFar, {
								m: name(bestShown.model),
								c: crit.toUpperCase(),
								v: f1(bestShown[crit])
							})}
						{/if}
					</p>
				{/if}
				{#if crit === 'aic'}<p class="note">{L.aicNote}</p>{/if}
				<Scoreboard
					metric={crit.toUpperCase()}
					yours={yourScore}
					best={sbBest}
					{bestLabel}
					yoursLabel={`${t(lang, 'fit.yours')}: ${name(yours)}`}
					format={f1}
					tolerance={0.0002}
				/>
			</div>
		{/if}

		<div class="plot" bind:clientWidth={boxWidth}>
			<Chart label={L.fcChart} height={chartHeight}>
				{#snippet children({ innerWidth, innerHeight })}
					{@const truth = world.series.slice(FROM_DAY - 1)}
					{@const tlo = Math.min(...truth)}
					{@const thi = Math.max(...truth)}
					{@const pad = (thi - tlo) * 0.15}
					{@const ylo = tlo - pad}
					{@const yhi = thi + pad}
					{@const clip = (v: number) => Math.min(yhi, Math.max(ylo, v))}
					{@const x = scaleLinear().domain([FROM_DAY, 180]).range([0, innerWidth])}
					{@const y = scaleLinear().domain([ylo, yhi]).range([innerHeight, 0])}
					{@const anchor = { x: TRAIN_N, y: train[TRAIN_N - 1] }}
					<AxisY
						scale={y}
						{innerWidth}
						ticks={5}
						grid
						label={L.level}
						format={(v) => fmt(lang, v, 0)}
					/>
					<AxisX scale={x} {innerHeight} ticks={8} label={L.day} format={(v) => String(v)} />
					<RuleX value={TRAIN_N + 0.5} xScale={x} {innerHeight} label={L.split} side="right" />
					<Line
						points={dayLine(truth, FROM_DAY)}
						xScale={x}
						yScale={y}
						color="var(--series-1)"
						width={2.5}
					/>
					{#if mode === 'model'}
						<Line
							points={[anchor, ...dayLine(yourForecast, TRAIN_N + 1)].map((pt) => ({
								x: pt.x,
								y: clip(pt.y)
							}))}
							xScale={x}
							yScale={y}
							color="var(--series-3)"
							dashed
						/>
					{/if}
					{#if shownForecast}
						<Line
							points={[anchor, ...dayLine(shownForecast, TRAIN_N + 1)].map((pt) => ({
								x: pt.x,
								y: clip(pt.y)
							}))}
							xScale={x}
							yScale={y}
							color={mode === 'manual' ? 'var(--series-3)' : 'var(--series-2)'}
							width={2.5}
						/>
					{/if}
				{/snippet}
			</Chart>
			<Legend items={legendItems} />
			{#if mode === 'model' && !shownForecast}<p class="note">{L.pending}</p>{/if}
			{#if mode === 'manual'}
				<Stems
					values={residAcf}
					band={residBand}
					label={L.resChart}
					title={L.resTitle}
					lagLabel={L.lag}
					color="var(--series-3)"
					height={150}
				/>
				<p class="note">
					{fill(L.resCount, { k: residOut, n: LAGS })}
					{residOk ? L.resOk : L.resBad}
				</p>
			{/if}
		</div>

		<div class="readout">
			{#if mode === 'manual'}
				<Scoreboard
					metric={L.metricBic}
					yours={yourBic}
					best={sbBest}
					{bestLabel}
					format={f1}
					tolerance={0.0002}
				/>
				{#if d !== 1}<p class="note">{fill(L.sameD, { d })}</p>{/if}
			{/if}
			{#if shownMae !== null}
				<p class="note tabular"><strong>{L.mae}:</strong> {maeText}</p>
			{/if}
			{@render coefTable()}
		</div>
	</div>
</div>

<PythonPanel
	code={python({ example, values: world.series, trainN: TRAIN_N, horizon: H, p, d, q })}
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
		display: flex;
		flex-wrap: wrap;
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
	.sim p.title {
		margin: 0 0 0.15rem;
		font-size: 0.9rem;
		font-weight: 600;
	}
	.pair {
		display: grid;
		grid-template-columns: repeat(2, minmax(0, 1fr));
		gap: 0.5rem 1.5rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.4fr) minmax(240px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
		display: grid;
		gap: 0.5rem;
	}
	.heatbox {
		display: grid;
		gap: 0.5rem;
		grid-column: 1 / -1;
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
		min-width: 0;
	}
	.sim p.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.sim p.note.strong {
		font-weight: 600;
		color: var(--ink);
	}
	.heat {
		border-collapse: separate;
		border-spacing: 4px;
		width: 100%;
		max-width: 34rem;
		table-layout: fixed;
	}
	.heat th {
		font-size: 0.8rem;
		font-weight: 400;
		color: var(--ink-2);
		text-align: center;
	}
	.heat th[scope='row'] {
		width: 4.5rem;
	}
	.cell {
		text-align: center;
		font-size: 0.85rem;
		height: 2.4rem;
		border-radius: 6px;
		border: 1px solid var(--border);
		background: var(--surface);
		color: var(--ink-2);
		padding: 0.1rem;
	}
	.cell.open {
		color: var(--ink);
	}
	.cell.current {
		border-color: var(--ink);
		border-width: 2px;
		font-weight: 700;
	}
	.cell.yours {
		box-shadow: inset 0 0 0 2px var(--series-3);
	}
	.cell.best {
		box-shadow: inset 0 0 0 2px var(--series-2);
		font-weight: 700;
	}
	.cell.best.yours {
		box-shadow:
			inset 0 0 0 2px var(--series-2),
			inset 0 0 0 4px var(--series-3);
	}
	.coefs {
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	.coefs caption {
		text-align: left;
		font-weight: 600;
		padding-bottom: 0.25rem;
	}
	.coefs th,
	.coefs td {
		padding: 0.15rem 0.75rem 0.15rem 0;
		text-align: left;
		font-weight: 400;
	}
	.coefs thead th {
		color: var(--ink-2);
	}
	@media (max-width: 720px) {
		.main,
		.pair {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
