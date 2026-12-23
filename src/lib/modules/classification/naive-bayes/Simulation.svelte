<script lang="ts">
	import { currentLang, fmt, t } from '#lib/i18n/index.ts';
	import { fitMultinomialNB, multinomialJLL, normalizeLog } from '#lib/ml/naiveBayes.ts';
	import {
		MESSAGE_CLASSES,
		VOCAB,
		countVector,
		messagesTest,
		messagesTrain
	} from '#lib/data/messages.ts';
	import Slider from '#lib/ui/Slider.svelte';
	import Button from '#lib/ui/Button.svelte';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';
	import Scoreboard from '#lib/ui/Scoreboard.svelte';
	import PlayControls from '#lib/ui/PlayControls.svelte';
	import { Stepper } from '#lib/ui/stepper.svelte.ts';
	import PythonPanel from '#lib/python/PythonPanel.svelte';
	import { python } from './python.ts';
	import Gaussian from './Gaussian.svelte';

	const SPAM = 1;
	const HAM = 0;
	const V = VOCAB.length;
	const MAX_COUNT = 3;

	const text = {
		en: {
			exWords: 'Spam (word counts)',
			exGauss: 'Shells (measurements)',
			scenarioWords:
				'27 training messages and 6 test messages, each reduced to which of 12 words it contains.',
			scenarioGauss:
				'50 shells of two kinds, measured by length and width in mm, and 40 new ones to test on.',
			alpha: 'Smoothing α',
			source: 'Message',
			srcTests: 'Test messages',
			srcCompose: 'Compose your own',
			round: 'Message {i} of {n}',
			ask: 'Multiply the word probabilities one by one, or go with your gut. Is it spam?',
			say: 'I say:',
			multNext: 'Multiply in the next word',
			multAll: 'Multiply all words',
			priorLabel: 'P(class)',
			prior: 'Start: the prior P(class)',
			step: 'After {n} of {m} words',
			word: 'Word',
			pSpam: 'P(word | spam)',
			pHam: 'P(word | not spam)',
			ratio: 'Ratio',
			product: 'Product so far',
			score: 'Score',
			spamIs: 'Spam is ×{r} more likely than not spam.',
			hamIs: 'Not spam is ×{r} more likely than spam.',
			even: 'Both are equally likely.',
			posterior: 'Posterior',
			you: 'You said {name}, the classifier says {alg} ({p} spam), the message is {truth}.',
			next: 'Next message',
			again: 'Play again',
			done: 'That was the last message. Change α in Algorithm mode and play again, or compose your own.',
			scoreMetric: 'Accuracy on the messages so far',
			indep:
				'“{w}” appears {n} times, so its factor goes in {n} times. Naive Bayes treats every occurrence as fresh, independent evidence. That is the naive assumption, and it can overstate the case.',
			composeHint: 'Click a word to add it (up to 3 times; one more click clears it).',
			composeEmpty: 'Pick some words: with none, only the prior is left.',
			tokens: 'Words of the message',
			tableTitle: 'The learned table',
			tableCap:
				'P(word | class) for all {v} words, with smoothing α = {a}. Highlighted rows are in the current message.',
			count: '×{n}',
			chip: '{w}: {n} times',
			clear: 'Clear',
			// Algorithm
			trainTitle: 'Training messages counted: {i} of {n}',
			trainNone: 'Nothing counted yet: every word starts equally likely.',
			adding: 'Message {i} ({cls}): “{txt}”',
			countsTitle: 'Count the words per class',
			cWord: 'Word',
			cSpam: 'Count in spam',
			cHam: 'Count in not spam',
			docs: 'Messages: {s} spam, {h} not spam. Prior P(spam) = {p}.',
			smoothTitle: 'Smooth the counts',
			smoothNote:
				'P(word | class) = (count + α) / (words in class + α · {v}). With α near 0, a word that never appeared in a class gets almost zero there, and a single such word nearly decides the message.',
			never: 'Never in {cls}: {words}.',
			testsTitle: 'Posterior for every test message',
			tMsg: 'Message',
			tP: 'P(spam)',
			tPred: 'Says',
			tTruth: 'Is',
			algAcc: 'The classifier gets {h} of {n} test messages right.',
			algNoteStep:
				'The table is built from the first {i} training messages only, so these posteriors are from a half-trained model.',
			trap: 'Try α = 0.01: the message “{m}” contains a word that never appeared in spam and one that never appeared in not spam, so both classes are nearly zeroed out.',
			spamName: 'spam',
			hamName: 'not spam'
		},
		de: {
			exWords: 'Spam (Wortzählungen)',
			exGauss: 'Muscheln (Messwerte)',
			scenarioWords:
				'27 Trainingsnachrichten und 6 Testnachrichten, jeweils reduziert auf die Frage, welche von 12 Wörtern sie enthalten.',
			scenarioGauss:
				'50 Muscheln zweier Arten, gemessen nach Länge und Breite in mm, und 40 neue zum Testen.',
			alpha: 'Glättung α',
			source: 'Nachricht',
			srcTests: 'Testnachrichten',
			srcCompose: 'Eigene bauen',
			round: 'Nachricht {i} von {n}',
			ask: 'Multipliziere die Wortwahrscheinlichkeiten nacheinander, oder entscheide aus dem Bauch. Ist es Spam?',
			say: 'Ich sage:',
			multNext: 'Nächstes Wort einrechnen',
			multAll: 'Alle Wörter einrechnen',
			priorLabel: 'P(Klasse)',
			prior: 'Start: die A-priori-Wahrscheinlichkeit P(Klasse)',
			step: 'Nach {n} von {m} Wörtern',
			word: 'Wort',
			pSpam: 'P(Wort | Spam)',
			pHam: 'P(Wort | kein Spam)',
			ratio: 'Verhältnis',
			product: 'Produkt bisher',
			score: 'Wert',
			spamIs: 'Spam ist ×{r} wahrscheinlicher als kein Spam.',
			hamIs: 'Kein Spam ist ×{r} wahrscheinlicher als Spam.',
			even: 'Beides ist gleich wahrscheinlich.',
			posterior: 'A-posteriori',
			you: 'Du hast {name} gesagt, der Klassifikator sagt {alg} ({p} Spam), die Nachricht ist {truth}.',
			next: 'Nächste Nachricht',
			again: 'Nochmal spielen',
			done: 'Das war die letzte Nachricht. Ändere α im Modus Algorithmus und spiel nochmal, oder bau dir eine eigene.',
			scoreMetric: 'Trefferquote bei den bisherigen Nachrichten',
			indep:
				'„{w}“ kommt {n}-mal vor, also geht sein Faktor {n}-mal ein. Naive Bayes behandelt jedes Vorkommen als neuen, unabhängigen Beleg. Das ist die naive Annahme, und sie kann den Fall übertreiben.',
			composeHint:
				'Klick ein Wort an, um es hinzuzufügen (bis zu 3-mal; ein weiterer Klick löscht es).',
			composeEmpty: 'Wähl ein paar Wörter: ohne Wörter bleibt nur die A-priori-Wahrscheinlichkeit.',
			tokens: 'Wörter der Nachricht',
			tableTitle: 'Die gelernte Tabelle',
			tableCap:
				'P(Wort | Klasse) für alle {v} Wörter, mit Glättung α = {a}. Hervorgehobene Zeilen stehen in der aktuellen Nachricht.',
			count: '×{n}',
			chip: '{w}: {n}-mal',
			clear: 'Leeren',
			trainTitle: 'Trainingsnachrichten gezählt: {i} von {n}',
			trainNone: 'Noch nichts gezählt: Jedes Wort beginnt gleich wahrscheinlich.',
			adding: 'Nachricht {i} ({cls}): „{txt}“',
			countsTitle: 'Zähle die Wörter je Klasse',
			cWord: 'Wort',
			cSpam: 'Anzahl in Spam',
			cHam: 'Anzahl in kein Spam',
			docs: 'Nachrichten: {s} Spam, {h} kein Spam. A-priori P(Spam) = {p}.',
			smoothTitle: 'Glätte die Zählungen',
			smoothNote:
				'P(Wort | Klasse) = (Anzahl + α) / (Wörter in der Klasse + α · {v}). Bei α nahe 0 bekommt ein Wort, das in einer Klasse nie vorkam, dort fast null, und ein einziges solches Wort entscheidet die Nachricht beinahe allein.',
			never: 'Nie in {cls}: {words}.',
			testsTitle: 'A-posteriori für jede Testnachricht',
			tMsg: 'Nachricht',
			tP: 'P(Spam)',
			tPred: 'Sagt',
			tTruth: 'Ist',
			algAcc: 'Der Klassifikator liegt bei {h} von {n} Testnachrichten richtig.',
			algNoteStep:
				'Die Tabelle entsteht nur aus den ersten {i} Trainingsnachrichten, diese Werte stammen also von einem halb trainierten Modell.',
			trap: 'Probier α = 0,01: Die Nachricht „{m}“ enthält ein Wort, das nie in Spam vorkam, und eins, das nie in kein Spam vorkam, daher werden beide Klassen fast auf null gedrückt.',
			spamName: 'Spam',
			hamName: 'kein Spam'
		}
	};

	const lang = $derived(currentLang());
	const L = $derived(text[lang]);
	const fill = (s: string, vars: Record<string, string | number>) =>
		s.replace(/\{(\w+)\}/g, (_, k) => String(vars[k]));
	const vocab = $derived(VOCAB.map((v) => v[lang]));
	const className = (c: number) => (c === SPAM ? L.spamName : L.hamName);
	const classLabel = $derived(MESSAGE_CLASSES.map((c) => c[lang]));
	const pct = (v: number, d = 0) => `${fmt(lang, v * 100, d)}\u00A0%`;
	const colorOf = (c: number) => (c === SPAM ? 'var(--series-2)' : 'var(--series-1)');
	/** Small numbers as 1.2 × 10⁻⁴. */
	const SUP = '⁰¹²³⁴⁵⁶⁷⁸⁹';
	function sci(v: number): string {
		if (v === 0) return '0';
		if (v >= 0.01) return fmt(lang, v, 3);
		const [m, e] = v.toExponential(1).split('e');
		const sup = String(-Number(e))
			.split('')
			.map((d) => SUP[Number(d)])
			.join('');
		return `${fmt(lang, Number(m), 1)} · 10⁻${sup}`;
	}

	const trainX = messagesTrain.map((m) => countVector(m.words));
	const trainY: number[] = messagesTrain.map((m) => m.label);
	const N_TRAIN = trainX.length;
	const tests = messagesTest;
	const N_TESTS = tests.length;
	const testX = tests.map((m) => countVector(m.words));

	let example = $state<'words' | 'gauss'>('words');
	let gaussCode = $state('');
	const exampleOptions = $derived([
		{ value: 'words' as const, label: L.exWords },
		{ value: 'gauss' as const, label: L.exGauss }
	]);
	function setExample(next: 'words' | 'gauss') {
		if (next === example) return;
		example = next;
		reset();
		mode = 'manual';
	}

	let mode = $state<'manual' | 'model'>('manual');
	let source = $state<'tests' | 'compose'>('tests');
	let alpha = $state(1);
	let round = $state(0);
	let step = $state(0);
	let finished = $state(false);
	let guesses = $state<(number | null)[]>(Array(N_TESTS).fill(null));
	let composed = $state<number[]>(
		[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0].map((_, j) => (j === 0 ? 1 : 0))
	);

	const stepper = new Stepper({ interval: 450 });
	stepper.load(N_TRAIN + 1, { play: false });
	stepper.index = N_TRAIN;
	$effect(() => () => stepper.pause());

	const model = $derived(fitMultinomialNB(trainX, trainY, { alpha, nClasses: 2 }));
	const predict = (mdl: ReturnType<typeof fitMultinomialNB> | null, row: number[]) =>
		mdl ? normalizeLog(multinomialJLL(mdl, row)) : [0.5, 0.5];

	// ---- You mode ---------------------------------------------------------------
	const composing = $derived(source === 'compose');
	const cur = $derived(tests[round]);
	const counts = $derived(composing ? composed : testX[round]);
	/** One entry per occurrence, in vocabulary order. */
	const tokens = $derived(counts.flatMap((n, j) => Array<number>(n).fill(j)));
	const guess = $derived(guesses[round]);
	const revealed = $derived(guess !== null);
	const shown = $derived(composing || revealed ? tokens.length : Math.min(step, tokens.length));
	const partial = $derived.by(() => {
		const row = new Array<number>(V).fill(0);
		for (let i = 0; i < shown; i++) row[tokens[i]]++;
		return row;
	});
	const jll = $derived(multinomialJLL(model, partial));
	const post = $derived(normalizeLog(jll));
	const logOdds = $derived(jll[SPAM] - jll[HAM]);
	const oddsText = $derived.by(() => {
		if (Math.abs(logOdds) < 0.005) return L.even;
		const r = Math.exp(Math.abs(logOdds));
		const rs = r >= 100 ? fmt(lang, r, 0) : fmt(lang, r, 1);
		return fill(logOdds > 0 ? L.spamIs : L.hamIs, { r: rs });
	});
	const finalPost = $derived(predict(model, counts));
	const algSays = $derived(finalPost[SPAM] >= 0.5 ? SPAM : HAM);
	const repeated = $derived(counts.findIndex((n) => n >= 2));
	const probs = $derived(model.featureLogProb.map((r) => r.map(Math.exp)));
	const maxP = $derived(Math.max(...probs.flat()));
	const priors = $derived(model.classLogPrior.map(Math.exp));

	const played = $derived(guesses.flatMap((g, i) => (g === null ? [] : [i])));
	const yourHits = $derived(played.filter((i) => guesses[i] === tests[i].label).length);
	const algHits = $derived(
		played.filter((i) => (predict(model, testX[i])[SPAM] >= 0.5 ? SPAM : HAM) === tests[i].label)
			.length
	);

	function guessNow(c: number) {
		if (revealed) return;
		guesses[round] = c;
	}
	function nextWord() {
		if (step < tokens.length) step++;
	}
	function next() {
		if (round < N_TESTS - 1) {
			round++;
			step = 0;
		} else finished = true;
	}
	function restart() {
		guesses = Array(N_TESTS).fill(null);
		round = 0;
		step = 0;
		finished = false;
	}
	function toggleWord(j: number) {
		composed[j] = (composed[j] + 1) % (MAX_COUNT + 1);
	}
	function reset() {
		stepper.pause();
		stepper.index = N_TRAIN;
		alpha = 1;
		composed = composed.map(() => 0);
		composed[0] = 1;
		restart();
	}
	$effect(() => {
		if (mode !== 'model') stepper.pause();
	});

	// ---- Algorithm mode ---------------------------------------------------------
	const algN = $derived(stepper.index);
	const algModel = $derived(
		algN === 0
			? null
			: fitMultinomialNB(trainX.slice(0, algN), trainY.slice(0, algN), { alpha, nClasses: 2 })
	);
	const algCounts = $derived(
		[HAM, SPAM].map((c) =>
			algModel ? algModel.featureCount[c] : (new Array(V).fill(0) as number[])
		)
	);
	const algProbs = $derived(
		[HAM, SPAM].map((c) =>
			algModel ? algModel.featureLogProb[c].map(Math.exp) : (new Array(V).fill(1 / V) as number[])
		)
	);
	const algMax = $derived(Math.max(...algProbs.flat()));
	const nSpamDocs = $derived(trainY.slice(0, algN).filter((c) => c === SPAM).length);
	const algPriorSpam = $derived(algN ? nSpamDocs / algN : 0.5);
	const addedMsg = $derived(algN > 0 ? messagesTrain[algN - 1] : null);
	const addedSet = $derived(new Set(addedMsg?.words ?? []));
	const algTests = $derived(testX.map((row) => predict(algModel, row)));
	const algHitsAll = $derived(
		algTests.filter((p, i) => (p[SPAM] >= 0.5 ? SPAM : HAM) === tests[i].label).length
	);
	const neverIn = $derived(
		[HAM, SPAM].map((c) => vocab.filter((_, j) => algCounts[c][j] === 0 && algN === N_TRAIN))
	);
	const trapMsg = $derived(tests[4][lang]);

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
	const sourceOptions = $derived([
		{ value: 'tests' as const, label: L.srcTests },
		{ value: 'compose' as const, label: L.srcCompose }
	]);
</script>

{#snippet bar(v: number, max: number, color: string)}
	<span class="barbox"
		><span class="barfill" style:width="{(v / max) * 100}%" style:background={color}></span></span
	>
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
		<p class="note scenario">{example === 'gauss' ? L.scenarioGauss : L.scenarioWords}</p>
	</div>
	{#if example === 'gauss'}
		<Gaussian bind:code={gaussCode} />
	{:else}
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>

		<div class="controls">
			<Slider
				label={L.alpha}
				bind:value={alpha}
				min={0.01}
				max={3}
				step={0.01}
				format={(v) => fmt(lang, v, 2)}
			/>
			<div class="buttons">
				<Button onclick={reset}>{t(lang, 'controls.reset')}</Button>
			</div>
		</div>

		{#if mode === 'manual'}
			<div class="field">
				<span class="label">{L.source}</span>
				<SegmentedControl label={L.source} options={sourceOptions} bind:value={source} />
			</div>

			<div class="main">
				<div class="left">
					{#if composing}
						<div class="chips" role="group" aria-label={L.tokens}>
							{#each vocab as w, j (j)}
								<button
									type="button"
									class="chip"
									class:on={composed[j] > 0}
									aria-label={fill(L.chip, { w, n: composed[j] })}
									onclick={() => toggleWord(j)}
								>
									{w}{#if composed[j] > 0}<strong> ×{composed[j]}</strong>{/if}
								</button>
							{/each}
						</div>
						<p class="note">{L.composeHint}</p>
						<div class="buttons">
							<Button onclick={() => (composed = composed.map(() => 0))}>{L.clear}</Button>
						</div>
					{:else if !finished}
						<p class="round">{fill(L.round, { i: round + 1, n: N_TESTS })}</p>
						<p class="msg">{lang === 'de' ? `„${cur[lang]}“` : `“${cur[lang]}”`}</p>
					{/if}

					{#if !finished || composing}
						<p class="label">{L.tokens}</p>
						{#if tokens.length === 0}
							<p class="note">{L.composeEmpty}</p>
						{:else}
							<table class="grid tokens">
								<thead>
									<tr>
										<th>{L.word}</th>
										<th>{L.pSpam}</th>
										<th>{L.pHam}</th>
										<th class="r">{L.ratio}</th>
									</tr>
								</thead>
								<tbody>
									{#each tokens as j, i (i)}
										{@const ratio = probs[SPAM][j] / probs[HAM][j]}
										<tr class:future={i >= shown} class:active={i === shown - 1 && !composing}>
											<td><strong>{vocab[j]}</strong></td>
											<td>
												{@render bar(probs[SPAM][j], maxP, colorOf(SPAM))}
												<span class="tabular">{pct(probs[SPAM][j], 1)}</span>
											</td>
											<td>
												{@render bar(probs[HAM][j], maxP, colorOf(HAM))}
												<span class="tabular">{pct(probs[HAM][j], 1)}</span>
											</td>
											<td class="r tabular">×{fmt(lang, ratio, ratio >= 10 ? 0 : 2)}</td>
										</tr>
									{/each}
								</tbody>
							</table>
						{/if}

						<div class="running" role="status">
							<p class="label">
								{shown === 0 ? L.prior : fill(L.step, { n: shown, m: tokens.length })}
							</p>
							{#each [SPAM, HAM] as c (c)}
								<div class="vrow">
									<span class="vname">{className(c)}</span>
									<strong class="tabular">{pct(post[c], 1)}</strong>
									<span class="prod tabular">{L.score}: {sci(Math.exp(jll[c]))}</span>
									{@render bar(post[c], 1, colorOf(c))}
								</div>
							{/each}
							<p class="verdict">{oddsText}</p>
						</div>

						{#if repeated >= 0}
							<p class="note">{fill(L.indep, { w: vocab[repeated], n: counts[repeated] })}</p>
						{/if}

						{#if !composing}
							{#if !revealed}
								<div class="buttons">
									<Button onclick={nextWord} disabled={step >= tokens.length}>{L.multNext}</Button>
									<Button onclick={() => (step = tokens.length)} disabled={step >= tokens.length}>
										{L.multAll}
									</Button>
								</div>
								<div class="guess" role="group" aria-label={L.say}>
									<span class="label">{L.say}</span>
									{#each [SPAM, HAM] as c (c)}
										<button type="button" class="choice" onclick={() => guessNow(c)}>
											<span class="swatch" style:background={colorOf(c)}></span>
											{className(c)}
										</button>
									{/each}
								</div>
								<p class="note">{L.ask}</p>
							{:else}
								<p class="note">
									{fill(L.you, {
										name: className(guess ?? 0),
										alg: className(algSays),
										p: pct(finalPost[SPAM]),
										truth: className(cur.label)
									})}
								</p>
								<div class="buttons">
									<Button variant="primary" onclick={next}>{L.next}</Button>
								</div>
							{/if}
						{/if}
					{:else}
						<p class="note">{L.done}</p>
						<div class="buttons">
							<Button variant="primary" onclick={restart}>{L.again}</Button>
						</div>
					{/if}
					{#if played.length && !composing}
						<Scoreboard
							metric="{L.scoreMetric} ({played.length}/{N_TESTS})"
							yours={yourHits / played.length}
							best={algHits / played.length}
							higherIsBetter
							tolerance={0}
							format={(v) => pct(v)}
						/>
					{/if}
				</div>

				<div class="right">
					<p class="label">{L.tableTitle}</p>
					<table class="grid">
						<thead>
							<tr>
								<th>{L.word}</th>
								<th>{L.pSpam}</th>
								<th>{L.pHam}</th>
							</tr>
						</thead>
						<tbody>
							<tr class="priorrow">
								<td><em>{L.priorLabel}</em></td>
								<td class="tabular">{pct(priors[SPAM], 0)}</td>
								<td class="tabular">{pct(priors[HAM], 0)}</td>
							</tr>
							{#each vocab as w, j (j)}
								<tr class:hl={counts[j] > 0 && !finished}>
									<td>{w}</td>
									<td>
										{@render bar(probs[SPAM][j], maxP, colorOf(SPAM))}
										<span class="tabular">{pct(probs[SPAM][j], 1)}</span>
									</td>
									<td>
										{@render bar(probs[HAM][j], maxP, colorOf(HAM))}
										<span class="tabular">{pct(probs[HAM][j], 1)}</span>
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
					<p class="note">{fill(L.tableCap, { v: V, a: fmt(lang, alpha, 2) })}</p>
				</div>
			</div>
		{:else}
			<PlayControls {stepper} />
			<div class="main">
				<div class="left">
					<p class="label">{fill(L.trainTitle, { i: algN, n: N_TRAIN })}</p>
					{#if addedMsg}
						<p class="msg small">
							{fill(L.adding, {
								i: algN,
								cls: classLabel[addedMsg.label],
								txt: addedMsg[lang]
							})}
						</p>
					{:else}
						<p class="note">{L.trainNone}</p>
					{/if}
					<p class="label">{L.countsTitle}</p>
					<table class="grid">
						<thead>
							<tr>
								<th>{L.cWord}</th>
								<th class="r">{L.cSpam}</th>
								<th class="r">{L.cHam}</th>
							</tr>
						</thead>
						<tbody>
							{#each vocab as w, j (j)}
								<tr class:hl={addedSet.has(j)}>
									<td>{w}</td>
									<td class="r tabular" class:zero={algCounts[SPAM][j] === 0}
										>{algCounts[SPAM][j]}</td
									>
									<td class="r tabular" class:zero={algCounts[HAM][j] === 0}>{algCounts[HAM][j]}</td
									>
								</tr>
							{/each}
						</tbody>
					</table>
					<p class="note">
						{fill(L.docs, {
							s: nSpamDocs,
							h: algN - nSpamDocs,
							p: pct(algPriorSpam, 0)
						})}
					</p>
				</div>

				<div class="right">
					<p class="label">{L.smoothTitle}</p>
					<table class="grid">
						<thead>
							<tr>
								<th>{L.word}</th>
								<th>{L.pSpam}</th>
								<th>{L.pHam}</th>
							</tr>
						</thead>
						<tbody>
							{#each vocab as w, j (j)}
								<tr class:hl={addedSet.has(j)}>
									<td>{w}</td>
									<td>
										{@render bar(algProbs[SPAM][j], algMax, colorOf(SPAM))}
										<span class="tabular">{pct(algProbs[SPAM][j], 1)}</span>
									</td>
									<td>
										{@render bar(algProbs[HAM][j], algMax, colorOf(HAM))}
										<span class="tabular">{pct(algProbs[HAM][j], 1)}</span>
									</td>
								</tr>
							{/each}
						</tbody>
					</table>
					<p class="note">{fill(L.smoothNote, { v: V })}</p>
					{#if algN === N_TRAIN}
						{#each [SPAM, HAM] as c (c)}
							{#if neverIn[c].length}
								<p class="note">
									{fill(L.never, { cls: className(c), words: neverIn[c].join(', ') })}
								</p>
							{/if}
						{/each}
						<p class="note">{fill(L.trap, { m: trapMsg })}</p>
					{/if}
				</div>
			</div>

			<div class="tests">
				<p class="label">{L.testsTitle}</p>
				<table class="grid">
					<thead>
						<tr>
							<th>{L.tMsg}</th>
							<th>{L.tP}</th>
							<th>{L.tPred}</th>
							<th>{L.tTruth}</th>
						</tr>
					</thead>
					<tbody>
						{#each tests as m, i (i)}
							{@const p = algTests[i][SPAM]}
							{@const says = p >= 0.5 ? SPAM : HAM}
							<tr>
								<td>{m[lang]}</td>
								<td>
									{@render bar(p, 1, colorOf(SPAM))}
									<span class="tabular">{pct(p, 1)}</span>
								</td>
								<td>{className(says)}</td>
								<td>
									{className(m.label)}
									<span class:ok={says === m.label} class:bad={says !== m.label} aria-hidden="true">
										{says === m.label ? '✓' : '✗'}
									</span>
								</td>
							</tr>
						{/each}
					</tbody>
				</table>
				<p class="note">{fill(L.algAcc, { h: algHitsAll, n: N_TESTS })}</p>
				{#if algN < N_TRAIN}
					<p class="note">{fill(L.algNoteStep, { i: algN })}</p>
				{/if}
			</div>
		{/if}
	{/if}
</div>

<PythonPanel
	code={example === 'gauss'
		? gaussCode
		: python({
				vocab,
				counts: trainX,
				labels: trainY,
				alpha,
				message: mode === 'manual' ? counts : testX[0]
			})}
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
		align-items: end;
		gap: 0.5rem 1.5rem;
	}
	.scenario {
		flex: 1 1 260px;
	}
	.controls {
		display: grid;
		grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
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
		margin: 0;
	}
	.buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.left,
	.right,
	.tests {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.6rem;
		min-width: 0;
	}
	.round {
		font-weight: 700;
		margin: 0;
	}
	.msg {
		margin: 0;
		font-size: 1.15rem;
		font-weight: 600;
	}
	.msg.small {
		font-size: 0.95rem;
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.grid {
		width: 100%;
		border-collapse: collapse;
		font-size: 0.85rem;
	}
	.grid th {
		text-align: left;
		font-weight: 600;
		color: var(--ink-2);
		padding: 0.2rem 0.4rem;
		border-bottom: 1px solid var(--border);
	}
	.grid td {
		padding: 0.2rem 0.4rem;
		border-bottom: 1px solid var(--grid);
	}
	.grid td {
		white-space: nowrap;
	}
	.grid .r {
		text-align: right;
	}
	.grid td :global(.barbox) {
		margin-right: 0.4rem;
	}
	.barbox {
		display: inline-block;
		vertical-align: middle;
		width: 2.2rem;
		height: 8px;
		border-radius: 4px;
		background: var(--grid);
		overflow: hidden;
	}
	.barfill {
		display: block;
		height: 100%;
	}
	tr.hl td {
		background: color-mix(in srgb, var(--series-3) 14%, transparent);
	}
	tr.active td {
		background: color-mix(in srgb, var(--series-3) 22%, transparent);
	}
	/* Rows not reached yet: muted text instead of opacity, which would fail the contrast check */
	tr.future,
	tr.future :global(*) {
		color: var(--ink-2);
		font-weight: normal;
	}
	td.zero {
		color: var(--critical-ink, var(--ink));
		font-weight: 700;
	}
	.priorrow td {
		color: var(--ink-2);
	}
	.ok {
		color: var(--ink);
		font-weight: 700;
	}
	.bad {
		color: var(--ink);
		font-weight: 700;
	}
	.running {
		display: grid;
		gap: 0.35rem;
	}
	.vrow {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.1rem 0.75rem;
		font-size: 0.9rem;
	}
	.vrow :global(.barbox) {
		grid-column: 1 / -1;
		width: 100%;
	}
	.prod {
		grid-column: 1 / -1;
		font-size: 0.8rem;
		color: var(--ink-2);
	}
	.verdict {
		font-weight: 700;
		margin: 0.25rem 0 0;
	}
	.guess {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.4rem;
	}
	.choice,
	.chip {
		display: inline-flex;
		align-items: center;
		gap: 0.5rem;
		border-radius: 8px;
		padding: 0.45rem 0.8rem;
		font-size: 0.95rem;
		font-weight: 600;
		cursor: pointer;
		border: 1px solid var(--border);
		background: var(--surface);
		color: var(--ink);
	}
	.choice:hover,
	.chip:hover {
		border-color: var(--accent);
	}
	.chip.on {
		border-color: var(--series-3);
		background: color-mix(in srgb, var(--series-3) 16%, var(--surface));
	}
	.chips {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.swatch {
		width: 12px;
		height: 12px;
		border-radius: 3px;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
