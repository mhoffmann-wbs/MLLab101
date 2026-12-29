import type { Localized } from '#lib/i18n/langs.ts';

/** A group of consecutive chapters, shown as a heading on the start page and in the navigation. */
export interface Part {
	id: string;
	title: Localized;
}

export const parts: Part[] = [
	{ id: 'foundations', title: { en: 'Foundations', de: 'Grundlagen' } },
	{ id: 'supervised', title: { en: 'Supervised learning', de: 'Überwachtes Lernen' } },
	{ id: 'unsupervised', title: { en: 'Unsupervised learning', de: 'Unüberwachtes Lernen' } },
	{ id: 'forecasting', title: { en: 'Forecasting', de: 'Prognosen' } },
	{ id: 'neural', title: { en: 'Neural networks', de: 'Neuronale Netze' } },
	{ id: 'trust', title: { en: 'Trust', de: 'Vertrauen' } }
];

export interface Chapter {
	id: string;
	number: number;
	/** Id of the part in `parts`; the chapters of a part must be consecutive. */
	part: string;
	title: Localized;
	summary: Localized;
}

/** Chapter order here is the order in navigation and on the start page. */
export const chapters: Chapter[] = [
	{
		id: 'features',
		number: 1,
		part: 'foundations',
		title: { en: 'Data & features', de: 'Daten & Features' },
		summary: {
			en: 'Scale, encode, combine and select the inputs before any model sees them.',
			de: 'Eingaben skalieren, kodieren, kombinieren und auswählen, bevor ein Modell sie sieht.'
		}
	},
	{
		id: 'regression',
		number: 2,
		part: 'supervised',
		title: { en: 'Regression', de: 'Regression' },
		summary: {
			en: 'Predict a number: fit lines and curves by hand, then watch gradient descent do it.',
			de: 'Eine Zahl vorhersagen: Geraden und Kurven von Hand anpassen, dann dem Gradientenabstieg zusehen.'
		}
	},
	{
		id: 'classification',
		number: 3,
		part: 'supervised',
		title: { en: 'Classification', de: 'Klassifikation' },
		summary: {
			en: 'Predict a class: draw boundaries, ask the questions of a decision tree, combine many trees.',
			de: 'Eine Klasse vorhersagen: Grenzen ziehen, die Fragen eines Entscheidungsbaums stellen, viele Bäume kombinieren.'
		}
	},
	{
		id: 'evaluation',
		number: 4,
		part: 'supervised',
		title: { en: 'Model evaluation', de: 'Modelle bewerten' },
		summary: {
			en: 'Thresholds, cross-validation and the bias–variance trade-off: how good is a model really?',
			de: 'Schwellenwerte, Kreuzvalidierung und der Bias-Varianz-Kompromiss: Wie gut ist ein Modell wirklich?'
		}
	},
	{
		id: 'clustering',
		number: 5,
		part: 'unsupervised',
		title: { en: 'Clustering', de: 'Clustering' },
		summary: {
			en: 'Find groups without labels: place cluster centres, grow dense regions, cut a dendrogram, fit Gaussian blobs and judge the result.',
			de: 'Gruppen ohne Labels finden: Clusterzentren setzen, dichte Regionen wachsen lassen, ein Dendrogramm schneiden, Gauß-Glocken anpassen und das Ergebnis bewerten.'
		}
	},
	{
		id: 'dimensionality-reduction',
		number: 6,
		part: 'unsupervised',
		title: { en: 'Dimensionality reduction', de: 'Dimensionsreduktion' },
		summary: {
			en: 'Squeeze many columns into a few: rotate the principal axis, compress digits, and lay out a map where look-alikes sit together.',
			de: 'Viele Spalten auf wenige verdichten: die Hauptachse drehen, Ziffern komprimieren und eine Karte legen, auf der Ähnliches nebeneinander liegt.'
		}
	},
	{
		id: 'time-series',
		number: 7,
		part: 'forecasting',
		title: { en: 'Time series', de: 'Zeitreihen' },
		summary: {
			en: 'Trend, seasonality and holidays: build a forecast from parts, then compare with the classics.',
			de: 'Trend, Saisonalität und Feiertage: eine Prognose aus Bausteinen bauen und mit den Klassikern vergleichen.'
		}
	},
	{
		id: 'neural-networks',
		number: 8,
		part: 'neural',
		title: { en: 'First networks', de: 'Erste Netze' },
		summary: {
			en: 'Set the weights of a neuron yourself, solve XOR by hand, then follow backpropagation step by step.',
			de: 'Die Gewichte eines Neurons selbst setzen, XOR von Hand lösen und dann der Backpropagation Schritt für Schritt folgen.'
		}
	},
	{
		id: 'deep-learning',
		number: 9,
		part: 'neural',
		title: { en: 'Deep learning', de: 'Deep Learning' },
		summary: {
			en: 'Train deeper nets: read the loss curves, regularise, normalise, stack convolutions, learn embeddings.',
			de: 'Tiefere Netze trainieren: Lernkurven lesen, regularisieren, normalisieren, Faltungen stapeln, Embeddings lernen.'
		}
	},
	{
		id: 'explainability',
		number: 10,
		part: 'trust',
		title: { en: 'Explainability & fairness', de: 'Erklärbarkeit & Fairness' },
		summary: {
			en: 'Why did the model decide this, and is it fair? Shuffle features, share out a prediction, compare groups.',
			de: 'Warum hat das Modell so entschieden, und ist das fair? Features mischen, eine Vorhersage aufteilen, Gruppen vergleichen.'
		}
	}
];

/** The parts in order, each with its chapters. Throws at build time if a part's chapters are not consecutive. */
export const partsWithChapters: (Part & { chapters: Chapter[] })[] = parts.map((p) => ({
	...p,
	chapters: chapters.filter((c) => c.part === p.id)
}));

{
	const seq = partsWithChapters.flatMap((p) => p.chapters);
	if (seq.length !== chapters.length || seq.some((c, i) => c !== chapters[i])) {
		throw new Error(
			'chapters.ts: every chapter needs a known part, and the chapters of a part must be consecutive'
		);
	}
}
