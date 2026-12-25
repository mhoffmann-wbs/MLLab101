import type { Localized } from '#lib/i18n/langs.ts';

export interface Chapter {
	id: string;
	number: number;
	title: Localized;
	summary: Localized;
}

/** Chapter order here is the order in navigation and on the start page. */
export const chapters: Chapter[] = [
	{
		id: 'features',
		number: 1,
		title: { en: 'Data & features', de: 'Daten & Features' },
		summary: {
			en: 'Scale, encode, combine and select the inputs before any model sees them.',
			de: 'Eingaben skalieren, kodieren, kombinieren und auswählen, bevor ein Modell sie sieht.'
		}
	},
	{
		id: 'regression',
		number: 2,
		title: { en: 'Regression', de: 'Regression' },
		summary: {
			en: 'Predict a number: fit lines and curves by hand, then watch gradient descent do it.',
			de: 'Eine Zahl vorhersagen: Geraden und Kurven von Hand anpassen, dann dem Gradientenabstieg zusehen.'
		}
	},
	{
		id: 'classification',
		number: 3,
		title: { en: 'Classification', de: 'Klassifikation' },
		summary: {
			en: 'Predict a class: draw boundaries, ask the questions of a decision tree, combine many trees.',
			de: 'Eine Klasse vorhersagen: Grenzen ziehen, die Fragen eines Entscheidungsbaums stellen, viele Bäume kombinieren.'
		}
	},
	{
		id: 'evaluation',
		number: 4,
		title: { en: 'Model evaluation', de: 'Modelle bewerten' },
		summary: {
			en: 'Thresholds, cross-validation and the bias–variance trade-off: how good is a model really?',
			de: 'Schwellenwerte, Kreuzvalidierung und der Bias-Varianz-Kompromiss: Wie gut ist ein Modell wirklich?'
		}
	},
	{
		id: 'unsupervised',
		number: 5,
		title: { en: 'Unsupervised learning', de: 'Unüberwachtes Lernen' },
		summary: {
			en: 'Find structure without labels: place cluster centres, cut a dendrogram, rotate the principal axis.',
			de: 'Struktur ohne Labels finden: Clusterzentren setzen, ein Dendrogramm schneiden, die Hauptachse drehen.'
		}
	},
	{
		id: 'time-series',
		number: 6,
		title: { en: 'Time series', de: 'Zeitreihen' },
		summary: {
			en: 'Trend, seasonality and holidays: build a forecast from parts, then compare with the classics.',
			de: 'Trend, Saisonalität und Feiertage: eine Prognose aus Bausteinen bauen und mit den Klassikern vergleichen.'
		}
	},
	{
		id: 'neural-networks',
		number: 7,
		title: { en: 'Neural networks', de: 'Neuronale Netze' },
		summary: {
			en: 'Set the weights of a neuron yourself, solve XOR by hand, then follow backpropagation step by step.',
			de: 'Die Gewichte eines Neurons selbst setzen, XOR von Hand lösen und dann der Backpropagation Schritt für Schritt folgen.'
		}
	},
	{
		id: 'explainability',
		number: 8,
		title: { en: 'Explainability & fairness', de: 'Erklärbarkeit & Fairness' },
		summary: {
			en: 'Why did the model decide this, and is it fair? Shuffle features, share out a prediction, compare groups.',
			de: 'Warum hat das Modell so entschieden, und ist das fair? Features mischen, eine Vorhersage aufteilen, Gruppen vergleichen.'
		}
	},
	{
		id: 'deep-learning',
		number: 9,
		title: { en: 'Deep learning', de: 'Deep Learning' },
		summary: {
			en: 'Train deeper nets: read the loss curves, regularise, normalise, stack convolutions, learn embeddings.',
			de: 'Tiefere Netze trainieren: Lernkurven lesen, regularisieren, normalisieren, Faltungen stapeln, Embeddings lernen.'
		}
	}
];
