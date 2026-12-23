import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'Decomposition', de: 'Zerlegung' },
	summary: {
		en: 'Split eight years of monthly bike rentals into trend, yearly season and residual: first by hand with a line and twelve dots, then with the classical moving-average method.',
		de: 'Zerlege acht Jahre monatlicher Fahrradausleihen in Trend, Jahresmuster und Rest: erst von Hand mit einer Geraden und zwölf Punkten, dann mit der klassischen Methode des gleitenden Durchschnitts.'
	},
	related: [
		'time-series/exponential-smoothing',
		'time-series/prophet',
		'regression/linear-regression'
	]
} satisfies ModuleMetaInput;
