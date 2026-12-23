import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: { en: 'ARIMA', de: 'ARIMA' },
	summary: {
		en: 'Difference a wandering lake level, read the orders off the ACF and PACF charts, fit an ARIMA model and compare it with the best one from an order search.',
		de: 'Differenziere einen wandernden Seepegel, lies die Ordnungen aus ACF und PACF ab, passe ein ARIMA-Modell an und vergleiche es mit dem besten aus einer Ordnungssuche.'
	},
	related: [
		'time-series/lag-features',
		'time-series/exponential-smoothing',
		'evaluation/hyperparameter-search'
	]
} satisfies ModuleMetaInput;
