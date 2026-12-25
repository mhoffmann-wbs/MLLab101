import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'Confusion matrix & threshold', de: 'Konfusionsmatrix & Schwellenwert' },
	summary: {
		en: 'Decide from which defect score a part gets flagged, watch the confusion matrix and the ROC curve react, and compare your threshold with the best one.',
		de: 'Entscheide, ab welchem Fehlerwert ein Teil markiert wird, sieh zu, wie Konfusionsmatrix und ROC-Kurve reagieren, und vergleiche deinen Schwellenwert mit dem besten.'
	},
	related: [
		'classification/logistic-regression',
		'evaluation/cross-validation',
		'classification/naive-bayes',
		'explainability/fairness-metrics'
	]
} satisfies ModuleMetaInput;
