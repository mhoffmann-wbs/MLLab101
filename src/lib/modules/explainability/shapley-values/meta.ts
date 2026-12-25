import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Shapley values by hand', de: 'Shapley-Werte von Hand' },
	summary: {
		en: 'Add the features of one applicant one by one and book each change of the prediction to the feature just added. The order matters, so average over all orders.',
		de: 'Füge die Merkmale eines Antrags nacheinander hinzu und buche jede Änderung der Vorhersage auf das gerade hinzugefügte Merkmal. Die Reihenfolge spielt eine Rolle, also mittle über alle Reihenfolgen.'
	},
	related: [
		'explainability/permutation-importance',
		'explainability/partial-dependence',
		'explainability/misleading-coefficients',
		'explainability/fairness-metrics',
		'classification/forest-boosting'
	]
} satisfies ModuleMetaInput;
