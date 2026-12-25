import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 50,
	title: { en: 'Ridge & Lasso', de: 'Ridge & Lasso' },
	summary: {
		en: 'Give the weights a budget. Pick the best model inside a circle or a diamond and see why only the diamond drops a feature entirely.',
		de: 'Gib den Gewichten ein Budget. Such das beste Modell in einem Kreis oder einer Raute und sieh, warum nur die Raute ein Merkmal ganz herauswirft.'
	},
	related: [
		'regression/polynomial-regression',
		'features/feature-selection',
		'evaluation/hyperparameter-search',
		'deep-learning/regularization'
	]
} satisfies ModuleMetaInput;
