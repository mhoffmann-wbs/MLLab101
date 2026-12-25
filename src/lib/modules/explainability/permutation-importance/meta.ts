import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'Permutation importance', de: 'Permutation Importance' },
	summary: {
		en: 'Rank the features of a loan model, shuffle one column at a time and watch the accuracy fall, then compare with the model’s built-in importance.',
		de: 'Ordne die Merkmale eines Kreditmodells nach Wichtigkeit, mische jeweils eine Spalte und sieh die Genauigkeit sinken, und vergleiche dann mit der eingebauten Wichtigkeit des Modells.'
	},
	related: [
		'classification/forest-boosting',
		'explainability/partial-dependence',
		'explainability/shapley-values',
		'explainability/misleading-coefficients'
	]
} satisfies ModuleMetaInput;
