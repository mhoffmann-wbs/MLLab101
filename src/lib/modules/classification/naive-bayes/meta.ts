import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 60,
	title: { en: 'Naive Bayes', de: 'Naive Bayes' },
	summary: {
		en: 'Multiply the per-word probabilities yourself to decide whether a message is spam, then watch the table being counted and smoothed.',
		de: 'Multipliziere die Wortwahrscheinlichkeiten selbst, um zu entscheiden, ob eine Nachricht Spam ist, und sieh dann zu, wie die Tabelle gezählt und geglättet wird.'
	},
	related: [
		'classification/logistic-regression',
		'unsupervised/gaussian-mixture',
		'evaluation/threshold'
	]
} satisfies ModuleMetaInput;
