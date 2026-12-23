import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'Encoding categories', de: 'Kategorien kodieren' },
	summary: {
		en: 'A linear model needs numbers, but a district is a name. Give each district a code yourself and see why the order and spacing matter, then let one-hot encoding learn a shift per district.',
		de: 'Ein lineares Modell braucht Zahlen, aber ein Stadtteil ist ein Name. Gib jedem Stadtteil selbst eine Zahl, sieh, warum Reihenfolge und Abstände zählen, und lass One-Hot-Kodierung eine Verschiebung pro Stadtteil lernen.'
	},
	related: [
		'regression/multiple-regression',
		'features/feature-scaling',
		'features/polynomial-features'
	]
} satisfies ModuleMetaInput;
