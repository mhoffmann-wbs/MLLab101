import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'Partial dependence & ICE', de: 'Partial Dependence & ICE' },
	summary: {
		en: 'Sketch how the loan model’s prediction changes with one feature, then let the algorithm vary that feature for every applicant: one line each, and their average.',
		de: 'Skizziere, wie sich die Vorhersage des Kreditmodells mit einem Merkmal ändert, und lass dann den Algorithmus dieses Merkmal für jeden Antrag variieren: eine Linie pro Antrag und ihr Mittelwert.'
	},
	related: [
		'explainability/permutation-importance',
		'explainability/shapley-values',
		'explainability/misleading-coefficients',
		'classification/forest-boosting'
	]
} satisfies ModuleMetaInput;
