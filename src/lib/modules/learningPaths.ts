import type { Localized } from '#lib/i18n/langs.ts';
import { getModule, type ModuleMeta } from './registry.ts';

/** A suggested route through modules of several chapters, shown on the start page. */
export interface LearningPath {
	id: string;
	title: Localized;
	summary: Localized;
	/** Modules in reading order, as 'chapter/slug'. */
	steps: string[];
}

export const learningPaths: LearningPath[] = [
	{
		id: 'first-model',
		title: { en: 'Your first model', de: 'Dein erstes Modell' },
		summary: {
			en: 'Fit a line, see what the loss looks like, move on to classes, and learn to judge a model honestly.',
			de: 'Pass eine Gerade an, sieh dir den Verlust an, geh weiter zu Klassen und lerne, ein Modell ehrlich zu bewerten.'
		},
		steps: [
			'regression/linear-regression',
			'regression/loss-surface',
			'classification/logistic-regression',
			'evaluation/baselines',
			'evaluation/threshold',
			'evaluation/cross-validation'
		]
	},
	{
		id: 'before-the-model',
		title: { en: 'Prepare the data', de: 'Daten vorbereiten' },
		summary: {
			en: 'Most of the work happens before the fit: scale the columns, decide what counts as close, encode, build and choose the columns, and keep the future out.',
			de: 'Die meiste Arbeit passiert vor dem Fit: Spalten skalieren, festlegen, was als nah gilt, Spalten kodieren, bauen und auswählen, und die Zukunft draußen lassen.'
		},
		steps: [
			'features/feature-scaling',
			'features/distance-measures',
			'features/encoding',
			'features/polynomial-features',
			'features/feature-construction',
			'features/feature-selection',
			'features/data-leakage'
		]
	},
	{
		id: 'overfitting',
		title: { en: 'Fighting overfitting', de: 'Overfitting bekämpfen' },
		summary: {
			en: 'Watch a flexible model memorise noise, measure it with held-out data, and tame it with penalties and tuning.',
			de: 'Sieh zu, wie ein flexibles Modell Rauschen auswendig lernt, miss es mit zurückgehaltenen Daten und zähme es mit Strafen und Tuning.'
		},
		steps: [
			'regression/polynomial-regression',
			'evaluation/cross-validation',
			'evaluation/bias-variance',
			'regression/ridge-lasso',
			'evaluation/hyperparameter-search'
		]
	},
	{
		id: 'classifiers',
		title: { en: 'The classifier toolbox', de: 'Der Klassifikator-Werkzeugkasten' },
		summary: {
			en: 'Neighbours, questions, many trees, the widest street and counted words: five ways to draw a boundary.',
			de: 'Nachbarn, Fragen, viele Bäume, die breiteste Straße und gezählte Wörter: fünf Arten, eine Grenze zu ziehen.'
		},
		steps: [
			'classification/knn',
			'classification/decision-tree',
			'classification/forest-boosting',
			'classification/svm',
			'classification/naive-bayes'
		]
	},
	{
		id: 'structure',
		title: { en: 'Find structure without labels', de: 'Struktur ohne Labels finden' },
		summary: {
			en: 'Group points by distance, density and probability, build a family tree of clusters, and compress features.',
			de: 'Gruppiere Punkte nach Abstand, Dichte und Wahrscheinlichkeit, bau einen Stammbaum der Cluster und verdichte Features.'
		},
		steps: [
			'clustering/k-means',
			'clustering/cluster-quality',
			'clustering/gaussian-mixture',
			'clustering/dbscan',
			'clustering/hierarchical',
			'clustering/birch',
			'clustering/clustering-playground',
			'dimensionality-reduction/pca',
			'dimensionality-reduction/t-sne',
			'dimensionality-reduction/umap'
		]
	},
	{
		id: 'forecasting',
		title: { en: 'Forecasting', de: 'Prognosen' },
		summary: {
			en: 'Start from the baselines you have to beat, take a series apart, and build up to models that forecast it.',
			de: 'Beginne bei den Baselines, die du schlagen musst, zerleg eine Zeitreihe und arbeite dich zu Modellen hoch, die sie vorhersagen.'
		},
		steps: [
			'time-series/baselines',
			'time-series/decomposition',
			'time-series/exponential-smoothing',
			'time-series/arima',
			'time-series/prophet',
			'time-series/lag-features',
			'time-series/cross-validation'
		]
	},
	{
		id: 'neural-networks',
		title: { en: 'Neural networks from scratch', de: 'Neuronale Netze von Grund auf' },
		summary: {
			en: 'From gradient descent on a line to a single neuron, hidden layers, backpropagation and a network that reads digits.',
			de: 'Vom Gradientenabstieg auf einer Geraden zum einzelnen Neuron, zu versteckten Schichten, Backpropagation und einem Netz, das Ziffern liest.'
		},
		steps: [
			'regression/loss-surface',
			'neural-networks/perceptron',
			'neural-networks/activations-xor',
			'neural-networks/backpropagation',
			'neural-networks/optimizers',
			'neural-networks/mlp-digits',
			'neural-networks/convolution'
		]
	},
	{
		id: 'explain',
		title: { en: 'Look inside a model', de: 'In ein Modell hineinsehen' },
		summary: {
			en: 'Fit a boosted model, then ask what it relies on, how it reacts to one feature, why it decided one case, and whether it treats groups alike.',
			de: 'Pass ein Boosting-Modell an und frag dann, worauf es sich stützt, wie es auf ein Feature reagiert, warum es einen Fall so entschieden hat und ob es Gruppen gleich behandelt.'
		},
		steps: [
			'classification/forest-boosting',
			'explainability/permutation-importance',
			'explainability/partial-dependence',
			'explainability/shapley-values',
			'explainability/fairness-metrics'
		]
	},
	{
		id: 'deep-nets',
		title: { en: 'From perceptron to deep nets', de: 'Vom Perzeptron zu tiefen Netzen' },
		summary: {
			en: 'Start with one neuron and backpropagation, then learn to train deeper nets: when to stop, how to regularise and normalise, and what convolutions, embeddings and autoencoders learn.',
			de: 'Fang mit einem Neuron und Backpropagation an und lerne dann, tiefere Netze zu trainieren: wann du aufhörst, wie du regularisierst und normalisierst und was Faltungen, Embeddings und Autoencoder lernen.'
		},
		steps: [
			'neural-networks/perceptron',
			'neural-networks/backpropagation',
			'deep-learning/training-curves',
			'deep-learning/regularization',
			'deep-learning/batch-norm',
			'deep-learning/cnn-digits',
			'deep-learning/embeddings',
			'deep-learning/autoencoder'
		]
	}
];

/** The modules of a path, in order. */
export function pathModules(p: LearningPath): ModuleMeta[] {
	return p.steps.map((s) => {
		const [chapter, slug] = s.split('/');
		return getModule(chapter, slug)!;
	});
}

// Fail the build early on broken references, like registry.ts does for `related`.
const ids = new Set<string>();
for (const p of learningPaths) {
	if (ids.has(p.id)) throw new Error(`Learning path: duplicate id "${p.id}"`);
	ids.add(p.id);
	if (new Set(p.steps).size !== p.steps.length) {
		throw new Error(`Learning path "${p.id}" lists a module twice`);
	}
	for (const s of p.steps) {
		const [chapter, slug] = s.split('/');
		if (!getModule(chapter, slug))
			throw new Error(`Learning path "${p.id}" lists unknown module "${s}"`);
	}
}
