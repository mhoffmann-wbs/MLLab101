import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'Encoding categories', de: 'Kategorien kodieren' },
	summary: {
		en: 'A model needs numbers, but a district is a name. Choose the order of an ordinal code, place one line per district as one-hot encoding does, and see how target encoding handles a street with many rare levels, and where it leaks.',
		de: 'Ein Modell braucht Zahlen, aber ein Stadtteil ist ein Name. Wähle die Reihenfolge eines ordinalen Codes, setze eine Gerade pro Stadtteil wie die One-Hot-Kodierung und sieh, wie Target Encoding eine Straße mit vielen seltenen Ausprägungen kodiert und wo es leckt.'
	},
	related: [
		'regression/multiple-regression',
		'features/feature-scaling',
		'features/polynomial-features',
		'features/data-leakage'
	]
} satisfies ModuleMetaInput;
