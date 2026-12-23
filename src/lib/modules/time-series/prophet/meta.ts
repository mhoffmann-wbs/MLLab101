import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 50,
	title: { en: 'Prophet by hand', de: 'Prophet von Hand' },
	summary: {
		en: 'Build a forecasting model part by part for a zoo’s daily visitors: a bendable trend, yearly and weekly waves and holiday bumps. Then let least squares fit all parts at once and forecast 90 days.',
		de: 'Bau ein Prognosemodell Teil für Teil für die täglichen Zoobesucher: ein biegsamer Trend, Jahres- und Wochenwellen und Feiertagsdellen. Dann passt die Methode der kleinsten Quadrate alles auf einmal an und prognostiziert 90 Tage.'
	},
	related: ['time-series/decomposition', 'regression/multiple-regression', 'regression/ridge-lasso']
} satisfies ModuleMetaInput;
