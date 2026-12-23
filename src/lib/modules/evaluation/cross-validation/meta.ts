import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: {
		en: 'Train/test split & cross-validation',
		de: 'Train/Test-Split & Kreuzvalidierung'
	},
	summary: {
		en: 'Pick the test cars yourself and see how much one split’s error estimate depends on luck, then let K-fold cross-validation average that luck away, fold by fold.',
		de: 'Wähle die Testautos selbst und sieh, wie sehr die Fehlerschätzung eines einzelnen Splits vom Zufall abhängt. Dann mittelt die K-fache Kreuzvalidierung den Zufall Fold für Fold weg.'
	},
	related: [
		'regression/polynomial-regression',
		'time-series/cross-validation',
		'features/data-leakage',
		'evaluation/hyperparameter-search'
	]
} satisfies ModuleMetaInput;
