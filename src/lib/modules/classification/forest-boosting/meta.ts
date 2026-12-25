import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: { en: 'Random forest & boosting', de: 'Random Forest & Boosting' },
	summary: {
		en: 'Add small stumps one by one, each fixing what the others still get wrong, then compare with a forest of deep trees grown on bootstrap samples and averaged.',
		de: 'Füge kleine Stümpfe nacheinander hinzu, jeder korrigiert, was die anderen noch falsch machen, und vergleiche mit einem Wald aus tiefen Bäumen auf Bootstrap-Stichproben, deren Vorhersagen gemittelt werden.'
	},
	related: [
		'classification/decision-tree',
		'evaluation/bias-variance',
		'evaluation/hyperparameter-search',
		'explainability/permutation-importance'
	]
} satisfies ModuleMetaInput;
