<script lang="ts">
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { APPLICATION_FEATURES } from '#lib/data/applications.ts';
	import {
		dropColumnImportance,
		ensembleImportances,
		permutationImportance,
		permuteColumn,
		randomPermutations,
		type DropColumnImportance,
		type PermutationImportance,
		type Predict
	} from '#lib/ml/explain.ts';
	import { boostPredict, fitBoosting } from '#lib/ml/ensemble.ts';
	import type { Matrix } from '#lib/ml/linalg.ts';
	import { accuracy, logLoss } from '#lib/ml/metrics.ts';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Button from '#lib/ui/Button.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { FEATURE_LABELS, LOAN_MODEL, loanModel } from '../model.ts';
	import ImportanceBars from './ImportanceBars.svelte';
	import { python } from './python.ts';

	const text = {
		en: {
			rankTitle: 'Your ranking',
			yourRanking: 'Your ranking',
			order: 'Order',
			rankHint:
				'Which features does the model rely on? Put the most important one on top and move rows with the arrows. Then shuffle columns to test your guess.',
			up: 'Move {f} up',
			down: 'Move {f} down',
			shuffle: 'Shuffle {f}',
			shuffleShort: 'Shuffle',
			feature: 'Feature',
			rank: 'Rank',
			after: 'Accuracy after',
			drop: 'Drop',
			times: 'Shuffles',
			reset: 'Reset shuffles',
			baseline: 'Baseline accuracy (test rows)',
			tableTitle: 'First six test rows: {f} before and after shuffle no. {n}',
			noShuffle: 'Shuffle a column and the first six test rows appear here, before and after.',
			row: 'Row',
			before: 'Before',
			afterCol: 'After',
			repaid: 'Repaid',
			decBefore: 'Decision before',
			decAfter: 'Decision after',
			approve: 'approve',
			reject: 'reject',
			yes: 'yes',
			no: 'no',
			right: 'correct',
			wrong: 'wrong',
			computedOn: 'Computed on',
			testRows: 'Test rows',
			trainRows: 'Training rows',
			permTitle:
				'Permutation importance: drop in accuracy (bar = mean, whisker = ±1 std, dots = 10 repeats)',
			impTitle: 'Built-in impurity importance (share of the split gain in the trees)',
			baselineOn: 'Accuracy with nothing shuffled, {rows}',
			yourRank: 'Your rank',
			algRank: 'Algorithm rank (permutation, test rows)',
			metric: 'Rank agreement',
			metricNote:
				'Spearman rank correlation between your ranking and the permutation ranking on the test rows: 1 means the same order, 0 unrelated, −1 reversed.',
			bestBar: 'Algorithm (perfect agreement)',
			ppPoints: '{v} pp',
			rankTable: 'Your ranking and the algorithm’s',
			rankTableAlg: 'Algorithm',
			exShuffle: 'Shuffle a column',
			exDrop: 'Drop & refit',
			scenarioShuffle:
				'One fitted model, 120 test rows: shuffle one column and see how much accuracy the model loses.',
			scenarioDrop:
				'Train the model again without one column and score it on the 120 test rows by log loss (lower is better).',
			dropHint:
				'Rank the features by how much the model needs them, most important on top. Then drop one column at a time: the model is trained again on the other five, and the test log loss shows what it lost.',
			dropShort: 'Drop',
			dropAria: 'Drop {f} and refit',
			llAfter: 'Log loss',
			llChange: 'Change',
			resetDrops: 'Reset',
			baselineLL: 'Test log loss with all six columns',
			dropTableTitle:
				'First six test rows: P(repaid) with all columns and after refitting without {f}',
			noDrop:
				'Drop a column and the first six test rows appear here, with the probability of repayment before and after the refit.',
			pAll: 'P(repaid), all columns',
			pWithout: 'P(repaid), refit',
			dropTitle:
				'Drop-column importance: rise in test log loss when the model is refitted without the feature',
			permLLTitle:
				'Permutation importance on the same scale: rise in test log loss (bar = mean, whisker = ±1 std, dots = 10 repeats)',
			algRankDrop: 'Algorithm rank (drop column)',
			metricNoteDrop:
				'Spearman rank correlation between your ranking and the drop-column ranking: 1 means the same order, 0 unrelated, −1 reversed.'
		},
		de: {
			rankTitle: 'Dein Ranking',
			yourRanking: 'Dein Ranking',
			order: 'Reihenfolge',
			rankHint:
				'Auf welche Merkmale stützt sich das Modell? Setze das wichtigste nach oben und verschiebe Zeilen mit den Pfeilen. Dann mischst du Spalten, um deine Vermutung zu prüfen.',
			up: '{f} nach oben',
			down: '{f} nach unten',
			shuffle: '{f} mischen',
			shuffleShort: 'Mischen',
			feature: 'Merkmal',
			rank: 'Rang',
			after: 'Genauigkeit danach',
			drop: 'Rückgang',
			times: 'Mischungen',
			reset: 'Mischungen zurücksetzen',
			baseline: 'Basis-Genauigkeit (Testzeilen)',
			tableTitle: 'Erste sechs Testzeilen: {f} vor und nach Mischung Nr. {n}',
			noShuffle:
				'Mische eine Spalte, dann erscheinen hier die ersten sechs Testzeilen davor und danach.',
			row: 'Zeile',
			before: 'Vorher',
			afterCol: 'Nachher',
			repaid: 'Zurückgezahlt',
			decBefore: 'Entscheidung vorher',
			decAfter: 'Entscheidung nachher',
			approve: 'genehmigt',
			reject: 'abgelehnt',
			yes: 'ja',
			no: 'nein',
			right: 'richtig',
			wrong: 'falsch',
			computedOn: 'Berechnet auf',
			testRows: 'Testzeilen',
			trainRows: 'Trainingszeilen',
			permTitle:
				'Permutation Importance: Rückgang der Genauigkeit (Balken = Mittel, Whisker = ±1 Std., Punkte = 10 Wiederholungen)',
			impTitle: 'Eingebaute Impurity-Wichtigkeit (Anteil am Split-Gewinn der Bäume)',
			baselineOn: 'Genauigkeit ohne Mischen, {rows}',
			yourRank: 'Dein Rang',
			algRank: 'Rang des Algorithmus (Permutation, Testzeilen)',
			metric: 'Übereinstimmung der Ränge',
			metricNote:
				'Spearman-Rangkorrelation zwischen deinem Ranking und dem Permutations-Ranking auf den Testzeilen: 1 heißt gleiche Reihenfolge, 0 kein Zusammenhang, −1 umgekehrt.',
			bestBar: 'Algorithmus (volle Übereinstimmung)',
			ppPoints: '{v} PP',
			rankTable: 'Dein Ranking und das des Algorithmus',
			rankTableAlg: 'Algorithmus',
			exShuffle: 'Spalte mischen',
			exDrop: 'Weglassen & neu trainieren',
			scenarioShuffle:
				'Ein trainiertes Modell, 120 Testzeilen: Mische eine Spalte und sieh, wie viel Genauigkeit das Modell verliert.',
			scenarioDrop:
				'Trainiere das Modell ohne eine Spalte neu und bewerte es auf den 120 Testzeilen mit dem Log Loss (kleiner ist besser).',
			dropHint:
				'Ordne die Merkmale danach, wie sehr das Modell sie braucht, das wichtigste nach oben. Dann lässt du jeweils eine Spalte weg: Das Modell wird auf den übrigen fünf neu trainiert, und der Log Loss auf den Testzeilen zeigt, was ihm fehlt.',
			dropShort: 'Weglassen',
			dropAria: '{f} weglassen und neu trainieren',
			llAfter: 'Log Loss',
			llChange: 'Änderung',
			resetDrops: 'Zurücksetzen',
			baselineLL: 'Log Loss auf den Testzeilen mit allen sechs Spalten',
			dropTableTitle:
				'Erste sechs Testzeilen: P(zurückgezahlt) mit allen Spalten und nach Neutraining ohne {f}',
			noDrop:
				'Lass eine Spalte weg, dann erscheinen hier die ersten sechs Testzeilen mit der Rückzahlungswahrscheinlichkeit vor und nach dem Neutraining.',
			pAll: 'P(zurückgezahlt), alle Spalten',
			pWithout: 'P(zurückgezahlt), neu trainiert',
			dropTitle:
				'Drop-Column-Wichtigkeit: Anstieg des Log Loss auf den Testzeilen, wenn das Modell ohne das Merkmal neu trainiert wird',
			permLLTitle:
				'Permutation Importance auf derselben Skala: Anstieg des Log Loss auf den Testzeilen (Balken = Mittel, Whisker = ±1 Std., Punkte = 10 Wiederholungen)',
			algRankDrop: 'Rang des Algorithmus (Drop Column)',
			metricNoteDrop:
				'Spearman-Rangkorrelation zwischen deinem Ranking und dem Drop-Column-Ranking: 1 heißt gleiche Reihenfolge, 0 kein Zusammenhang, −1 umgekehrt.'
		}
	};

	const N_FEATURES = APPLICATION_FEATURES.length;
	const REPEATS = 10;
	const SHOWN_ROWS = 6;

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const label = (f: number) => FEATURE_LABELS[lang][APPLICATION_FEATURES[f]];

	const m = loanModel();
	const baseDecisions = m.classify(m.Xtest);
	const baseAcc = accuracy(m.ytest, baseDecisions);

	let example = $state<'shuffle' | 'drop'>('shuffle');
	let mode = $state<'manual' | 'model'>('manual');
	let rows = $state<'test' | 'train'>('test');
	const isDrop = $derived(example === 'drop');
	function setExample(v: 'shuffle' | 'drop') {
		example = v;
		reset();
		resetDrops();
		rows = 'test';
	}

	// Drop & refit: seven boosted models (all columns, then one per dropped column), about 0.2 s,
	// fitted the first time the example is opened. Both charts are scored by log loss.
	const negLogLoss = (y: ArrayLike<number>, p: ArrayLike<number>) => -logLoss(y, p);
	const fitLoan = (X: Matrix, y: ArrayLike<number>): Predict => {
		const b = fitBoosting(X, y, { loss: 'log_loss', ...LOAN_MODEL });
		return (Z) => Z.map((r) => boostPredict(b, r));
	};
	let dropCache: { drop: DropColumnImportance; perm: PermutationImportance } | undefined;
	function dropData() {
		dropCache ??= {
			drop: dropColumnImportance(fitLoan, m.Xtrain, m.ytrain, m.Xtest, m.ytest, negLogLoss),
			perm: permutationImportance(m.proba, m.Xtest, m.ytest, negLogLoss, {
				permutations: randomPermutations(m.Xtest.length, REPEATS, 1)
			})
		};
		return dropCache;
	}
	const dd = $derived(isDrop ? dropData() : null);
	let dropped = $state<Record<number, true>>({});
	let lastDrop = $state<number | null>(null);
	function dropFeature(f: number) {
		dropped[f] = true;
		lastDrop = f;
	}
	function resetDrops() {
		dropped = {};
		lastDrop = null;
	}

	// You: ranking (feature indices, most important first) and shuffle results
	let order = $state<number[]>([3, 5, 0, 4, 2, 1]);
	let seed = $state(1);
	interface Shuffle {
		acc: number;
		/** Sum of the drops over all shuffles of this feature, and how many. */
		count: number;
	}
	let shuffles = $state<Record<number, Shuffle>>({});
	let last = $state<{ feature: number; seed: number; perm: number[]; n: number } | null>(null);

	function shuffleColumn(f: number) {
		const perm = randomPermutations(m.Xtest.length, 1, seed)[0];
		const acc = accuracy(m.ytest, m.classify(permuteColumn(m.Xtest, f, perm)));
		const prev = shuffles[f];
		shuffles[f] = { acc, count: (prev?.count ?? 0) + 1 };
		last = { feature: f, seed, perm, n: shuffles[f].count };
		seed += 1;
	}
	function reset() {
		shuffles = {};
		last = null;
		seed = 1;
	}
	function move(pos: number, by: -1 | 1) {
		const to = pos + by;
		if (to < 0 || to >= order.length) return;
		const next = order.slice();
		[next[pos], next[to]] = [next[to], next[pos]];
		order = next;
		moved = `${label(next[to])}: ${to + 1}`;
	}
	let moved = $state('');

	// Algorithm
	const permOn = (which: 'test' | 'train') =>
		which === 'test'
			? permutationImportance(m.classify, m.Xtest, m.ytest, accuracy, {
					permutations: randomPermutations(m.Xtest.length, REPEATS, 1)
				})
			: permutationImportance(m.classify, m.Xtrain, m.ytrain, accuracy, {
					permutations: randomPermutations(m.Xtrain.length, REPEATS, 1)
				});
	const permTest = permOn('test');
	const perm = $derived(rows === 'test' ? permTest : permOn('train'));
	const impurity = ensembleImportances(m.booster.stages, N_FEATURES, false);

	const sortDesc = (v: number[]) => v.map((_, i) => i).sort((a, b) => v[b] - v[a] || a - b);
	/** rank[feature] = 1 for the most important. */
	function ranksOf(v: number[]): number[] {
		const r = new Array<number>(v.length);
		sortDesc(v).forEach((f, pos) => (r[f] = pos + 1));
		return r;
	}
	const algRanksShuffle = ranksOf(permTest.mean);
	const algRanks = $derived(dd ? ranksOf(dd.drop.importances) : algRanksShuffle);
	const yourRanks = $derived.by(() => {
		const r = new Array<number>(N_FEATURES);
		order.forEach((f, pos) => (r[f] = pos + 1));
		return r;
	});
	/** Spearman rank correlation without ties: 1 − 6 Σd² / (n (n² − 1)). */
	const spearman = $derived(
		1 -
			(6 * yourRanks.reduce((s, r, f) => s + (r - algRanks[f]) ** 2, 0)) /
				(N_FEATURES * (N_FEATURES ** 2 - 1))
	);

	const pct = (v: number) => `${fmt(lang, v * 100, 1)} %`;
	const pp = (v: number) => fill(L.ppPoints, { v: fmt(lang, v * 100, 1) });
	const f3 = (v: number) => fmt(lang, v, 2);
	const markCode = (f: number) => APPLICATION_FEATURES[f] === 'code';

	const permRows = $derived(
		sortDesc(perm.mean).map((f) => ({
			label: label(f),
			value: perm.mean[f],
			values: perm.importances[f],
			std: perm.std[f],
			mark: markCode(f)
		}))
	);
	const impRows = sortDesc(impurity).map((f) => ({
		label: '',
		f,
		value: impurity[f],
		mark: markCode(f)
	}));
	const impRowsL = $derived(impRows.map((r) => ({ ...r, label: label(r.f) })));
	const permDomain = $derived.by((): [number, number] => {
		const all = perm.importances.flat();
		return [Math.min(0, ...all) - 0.005, Math.max(...all) + 0.03];
	});
	const rowsName = $derived(rows === 'test' ? L.testRows : L.trainRows);
	const f4 = (v: number) => fmt(lang, v, 3);
	const signed = (v: number) => (v > 0 ? '+' : '') + fmt(lang, v, 3);
	const dropRows = $derived(
		dd
			? sortDesc(dd.drop.importances).map((f) => ({
					label: label(f),
					value: dd.drop.importances[f],
					mark: markCode(f)
				}))
			: []
	);
	const permLLRows = $derived(
		dd
			? sortDesc(dd.perm.mean).map((f) => ({
					label: label(f),
					value: dd.perm.mean[f],
					values: dd.perm.importances[f],
					std: dd.perm.std[f],
					mark: markCode(f)
				}))
			: []
	);
	const dropDomain = $derived.by((): [number, number] => {
		if (!dd) return [0, 1];
		const all = [...dd.perm.importances.flat(), ...dd.drop.importances];
		return [Math.min(0, ...all) - 0.005, Math.max(...all) + 0.01];
	});
	const dropTable = $derived(
		dd && lastDrop !== null
			? Array.from({ length: SHOWN_ROWS }, (_, i) => ({
					i,
					y: m.ytest[i],
					before: dd.drop.basePredictions[i],
					after: dd.drop.predictions[lastDrop!][i]
				}))
			: []
	);
	const exampleOptions = $derived([
		{ value: 'shuffle' as const, label: L.exShuffle },
		{ value: 'drop' as const, label: L.exDrop }
	]);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const rowOptions = $derived([
		{ value: 'test' as const, label: L.testRows },
		{ value: 'train' as const, label: L.trainRows }
	]);

	const tableRows = $derived(
		last
			? Array.from({ length: SHOWN_ROWS }, (_, i) => {
					const before = m.Xtest[i][last!.feature];
					const after = m.Xtest[last!.perm[i]][last!.feature];
					const shuffled = m.Xtest[i].slice();
					shuffled[last!.feature] = after;
					const decAfter = m.classify([shuffled])[0];
					return { i, before, after, y: m.ytest[i], decBefore: baseDecisions[i], decAfter };
				})
			: []
	);
	const dec = (d: number) => (d === 1 ? L.approve : L.reject);
	const mark = (d: number, y: number) => (d === y ? '✓' : '✗');
	const markText = (d: number, y: number) => (d === y ? L.right : L.wrong);
</script>

<div class="panel sim">
	<div class="fields top">
		<div class="field">
			<span class="label">{t(lang, 'fit.example')}</span>
			<SegmentedControl
				label={t(lang, 'fit.example')}
				options={exampleOptions}
				bind:value={() => example, setExample}
			/>
		</div>
		<p class="hint scenario">{isDrop ? L.scenarioDrop : L.scenarioShuffle}</p>
	</div>
	<div class="fields">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{#if mode === 'model' && !isDrop}
			<div class="field">
				<span class="label">{L.computedOn}</span>
				<SegmentedControl label={L.computedOn} options={rowOptions} bind:value={rows} />
			</div>
		{/if}
	</div>

	{#if mode === 'manual' && dd}
		<p class="hint">{L.dropHint}</p>
		<div class="tablewrap">
			<table class="rank tabular">
				<caption>{L.rankTitle}</caption>
				<thead>
					<tr>
						<th scope="col">{L.rank}</th>
						<th scope="col">{L.feature}</th>
						<th scope="col"><span class="sr">{L.order}</span></th>
						<th scope="col"><span class="sr">{L.dropShort}</span></th>
						<th scope="col" class="num">{L.llAfter}</th>
						<th scope="col" class="num">{L.llChange}</th>
					</tr>
				</thead>
				<tbody>
					{#each order as f, pos (f)}
						<tr class:sel={lastDrop === f}>
							<td>{pos + 1}</td>
							<th scope="row">{label(f)}</th>
							<td
								><div class="mv">
									<button
										type="button"
										class="arrow"
										aria-label={fill(L.up, { f: label(f) })}
										disabled={pos === 0}
										onclick={() => move(pos, -1)}>▲</button
									>
									<button
										type="button"
										class="arrow"
										aria-label={fill(L.down, { f: label(f) })}
										disabled={pos === N_FEATURES - 1}
										onclick={() => move(pos, 1)}>▼</button
									>
								</div></td
							>
							<td>
								<Button
									aria-label={fill(L.dropAria, { f: label(f) })}
									onclick={() => dropFeature(f)}>{L.dropShort}</Button
								>
							</td>
							<td class="num">{dropped[f] ? f4(-dd.drop.scores[f]) : '–'}</td>
							<td class="num">{dropped[f] ? signed(dd.drop.importances[f]) : '–'}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		<p class="sr" aria-live="polite">{moved}</p>
		<div class="row">
			<p class="base">
				<strong>{L.baselineLL}:</strong> <span class="tabular">{f4(-dd.drop.baseline)}</span>
			</p>
			<Button onclick={resetDrops} disabled={lastDrop === null}>{L.resetDrops}</Button>
		</div>

		<div class="readout" role="status">
			{#if lastDrop !== null}
				<h4>{fill(L.dropTableTitle, { f: label(lastDrop) })}</h4>
				<div class="tablewrap">
					<table class="rows tabular">
						<thead>
							<tr>
								<th scope="col">{L.row}</th>
								<th scope="col">{L.repaid}</th>
								<th scope="col" class="num">{L.pAll}</th>
								<th scope="col" class="num">{L.pWithout}</th>
							</tr>
						</thead>
						<tbody>
							{#each dropTable as r (r.i)}
								<tr>
									<td>{r.i + 1}</td>
									<td>{r.y === 1 ? L.yes : L.no}</td>
									<td class="num">{fmt(lang, r.before, 2)}</td>
									<td class="num">{fmt(lang, r.after, 2)}</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{:else}
				<p class="hint">{L.noDrop}</p>
			{/if}
		</div>
	{:else if mode === 'manual'}
		<p class="hint">{L.rankHint}</p>
		<div class="tablewrap">
			<table class="rank tabular">
				<caption>{L.rankTitle}</caption>
				<thead>
					<tr>
						<th scope="col">{L.rank}</th>
						<th scope="col">{L.feature}</th>
						<th scope="col"><span class="sr">{L.order}</span></th>
						<th scope="col"><span class="sr">{L.shuffleShort}</span></th>
						<th scope="col" class="num">{L.after}</th>
						<th scope="col" class="num">{L.drop}</th>
						<th scope="col" class="num narrow-hide">{L.times}</th>
					</tr>
				</thead>
				<tbody>
					{#each order as f, pos (f)}
						{@const s = shuffles[f]}
						<tr class:sel={last?.feature === f}>
							<td>{pos + 1}</td>
							<th scope="row">{label(f)}</th>
							<td
								><div class="mv">
									<button
										type="button"
										class="arrow"
										aria-label={fill(L.up, { f: label(f) })}
										disabled={pos === 0}
										onclick={() => move(pos, -1)}>▲</button
									>
									<button
										type="button"
										class="arrow"
										aria-label={fill(L.down, { f: label(f) })}
										disabled={pos === N_FEATURES - 1}
										onclick={() => move(pos, 1)}>▼</button
									>
								</div></td
							>
							<td>
								<Button
									aria-label={fill(L.shuffle, { f: label(f) })}
									onclick={() => shuffleColumn(f)}>{L.shuffleShort}</Button
								>
							</td>
							<td class="num">{s ? pct(s.acc) : '–'}</td>
							<td class="num">{s ? pp(baseAcc - s.acc) : '–'}</td>
							<td class="num narrow-hide">{s ? s.count : 0}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		<p class="sr" aria-live="polite">{moved}</p>
		<div class="row">
			<p class="base"><strong>{L.baseline}:</strong> <span class="tabular">{pct(baseAcc)}</span></p>
			<Button onclick={reset} disabled={last === null}>{L.reset}</Button>
		</div>

		<div class="readout" role="status">
			{#if last}
				<h4>{fill(L.tableTitle, { f: label(last.feature), n: last.n })}</h4>
				<div class="tablewrap">
					<table class="rows tabular">
						<thead>
							<tr>
								<th scope="col">{L.row}</th>
								<th scope="col" class="num">{L.before}</th>
								<th scope="col" class="num">{L.afterCol}</th>
								<th scope="col">{L.repaid}</th>
								<th scope="col">{L.decBefore}</th>
								<th scope="col">{L.decAfter}</th>
							</tr>
						</thead>
						<tbody>
							{#each tableRows as r (r.i)}
								<tr>
									<td>{r.i + 1}</td>
									<td class="num">{fmt(lang, r.before, 0)}</td>
									<td class="num" class:changed={r.before !== r.after}>{fmt(lang, r.after, 0)}</td>
									<td>{r.y === 1 ? L.yes : L.no}</td>
									<td>
										<span class:ok={r.decBefore === r.y} class:err={r.decBefore !== r.y}
											>{dec(r.decBefore)}
											<span aria-hidden="true">{mark(r.decBefore, r.y)}</span><span class="sr">
												({markText(r.decBefore, r.y)})</span
											></span
										>
									</td>
									<td>
										<span class:ok={r.decAfter === r.y} class:err={r.decAfter !== r.y}
											>{dec(r.decAfter)}
											<span aria-hidden="true">{mark(r.decAfter, r.y)}</span><span class="sr">
												({markText(r.decAfter, r.y)})</span
											></span
										>
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
				</div>
			{:else}
				<p class="hint">{L.noShuffle}</p>
			{/if}
		</div>
	{:else if dd}
		<p class="base">
			<strong>{L.baselineLL}:</strong> <span class="tabular">{f4(-dd.drop.baseline)}</span>
		</p>
		<div class="charts">
			<ImportanceBars
				rows={dropRows}
				color="var(--series-2)"
				format={f4}
				title={L.dropTitle}
				domain={dropDomain}
			/>
			<ImportanceBars
				rows={permLLRows}
				color="var(--series-4)"
				format={f4}
				title={L.permLLTitle}
				domain={dropDomain}
			/>
		</div>
		<div class="tablewrap">
			<table class="rank tabular">
				<caption>{L.rankTable}</caption>
				<thead>
					<tr>
						<th scope="col">{L.feature}</th>
						<th scope="col" class="num">{L.yourRank}</th>
						<th scope="col" class="num">{L.algRankDrop}</th>
					</tr>
				</thead>
				<tbody>
					{#each order as f (f)}
						<tr>
							<th scope="row">{label(f)}</th>
							<td class="num">{yourRanks[f]}</td>
							<td class="num">{algRanks[f]}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{:else}
		<p class="base">
			<strong>{fill(L.baselineOn, { rows: rowsName })}:</strong>
			<span class="tabular">{pct(perm.baseline)}</span>
		</p>
		<div class="charts">
			<ImportanceBars
				rows={permRows}
				color="var(--series-2)"
				format={f3}
				title={L.permTitle}
				domain={permDomain}
			/>
			<ImportanceBars
				rows={impRowsL}
				color="var(--series-4)"
				format={f3}
				title={L.impTitle}
				domain={[0, 0.35]}
			/>
		</div>
		<div class="tablewrap">
			<table class="rank tabular">
				<caption>{L.rankTable}</caption>
				<thead>
					<tr>
						<th scope="col">{L.feature}</th>
						<th scope="col" class="num">{L.yourRank}</th>
						<th scope="col" class="num">{L.algRank}</th>
					</tr>
				</thead>
				<tbody>
					{#each order as f (f)}
						<tr>
							<th scope="row">{label(f)}</th>
							<td class="num">{yourRanks[f]}</td>
							<td class="num">{algRanks[f]}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
	{/if}

	<div class="score">
		<Scoreboard
			metric={L.metric}
			yoursLabel={L.yourRanking}
			yours={spearman}
			best={1}
			bestLabel={L.bestBar}
			higherIsBetter
			format={(v) => fmt(lang, v, 2)}
			matchedText=""
			showGap={false}
		/>
		<p class="hint">{isDrop ? L.metricNoteDrop : L.metricNote}</p>
	</div>
</div>

<PythonPanel code={python({ rows, example })} />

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
	.top {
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
	.hint {
		margin: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.base {
		margin: 0;
	}
	.row {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem 1.5rem;
		align-items: center;
		justify-content: space-between;
	}
	.sr {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
	}
	.tablewrap {
		overflow-x: auto;
	}
	table {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.9rem;
	}
	caption {
		text-align: left;
		font-weight: 600;
		padding-bottom: 0.4rem;
	}
	th,
	td {
		text-align: left;
		padding: 0.3rem 0.5rem;
		border-bottom: 1px solid var(--border);
		font-weight: 400;
		white-space: nowrap;
	}
	thead th {
		color: var(--ink-2);
		font-weight: 600;
		font-size: 0.8rem;
		white-space: normal;
		vertical-align: bottom;
	}
	tbody th {
		font-weight: 600;
	}
	.num {
		text-align: right;
	}
	tr.sel {
		background: color-mix(in srgb, var(--series-3) 12%, transparent);
	}
	.mv {
		display: flex;
		gap: 0.2rem;
	}
	.arrow {
		border: 1px solid var(--border);
		background: var(--surface-2);
		color: var(--ink);
		border-radius: 6px;
		width: 2rem;
		height: 2rem;
		cursor: pointer;
		font-size: 0.75rem;
	}
	.arrow:hover:not(:disabled) {
		border-color: var(--accent);
	}
	.arrow:disabled {
		opacity: 0.35;
		cursor: default;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
	}
	.readout h4 {
		margin: 0;
		font-size: 0.95rem;
	}
	.changed {
		font-weight: 700;
		text-decoration: underline;
	}
	.ok {
		color: var(--ink);
	}
	.err {
		color: var(--ink);
		font-weight: 700;
	}
	@media (max-width: 560px) {
		.narrow-hide {
			display: none;
		}
		th,
		td {
			padding: 0.3rem 0.3rem;
		}
	}
	.charts {
		display: grid;
		gap: 1.5rem;
	}
</style>
