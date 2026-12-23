import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 60,
	title: { en: 'Lag features & ML', de: 'Lag-Features & ML' },
	summary: {
		en: 'Turn the past of a series into columns (yesterday, a week ago, rolling means, weekday), forecast with a regression model one day at a time, and see how a leaky feature fools the backtest.',
		de: 'Mach aus der Vergangenheit einer Zeitreihe Spalten (gestern, vor einer Woche, gleitende Mittel, Wochentag), prognostiziere mit einem Regressionsmodell Tag für Tag und sieh, wie ein Leck-Feature den Backtest täuscht.'
	},
	related: [
		'time-series/arima',
		'time-series/cross-validation',
		'classification/decision-tree',
		'regression/multiple-regression'
	]
} satisfies ModuleMetaInput;
