import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 50,
	title: { en: 'Data leakage', de: 'Data Leakage' },
	summary: {
		en: 'Choose the columns for a model that predicts late library loans at checkout, see how a column that only exists afterwards gives a near-perfect score on the past, and watch it collapse on next month’s loans.',
		de: 'Wähle die Spalten für ein Modell, das schon an der Ausleihtheke verspätete Rückgaben vorhersagt, sieh, wie eine Spalte, die es erst hinterher gibt, die Vergangenheit fast perfekt erklärt, und beobachte den Einbruch bei den Ausleihen des nächsten Monats.'
	},
	related: [
		'evaluation/cross-validation',
		'time-series/lag-features',
		'classification/logistic-regression'
	]
} satisfies ModuleMetaInput;
