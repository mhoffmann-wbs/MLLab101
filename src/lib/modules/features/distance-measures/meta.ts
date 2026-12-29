import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 15,
	title: { en: 'Distance measures', de: 'Abstandsmaße' },
	summary: {
		en: 'Straight line, city blocks, the largest single gap or only the direction: pick the five nearest flats yourself under each measure, then watch the shape of "near" grow from a circle into a diamond, a square or a wedge.',
		de: 'Luftlinie, Häuserblocks, der größte einzelne Unterschied oder nur die Richtung: Wähle unter jedem Maß selbst die fünf nächsten Wohnungen und sieh dann, wie die Form von „nah“ als Kreis, Raute, Quadrat oder Keil wächst.'
	},
	related: [
		'features/feature-scaling',
		'classification/knn',
		'regression/ridge-lasso',
		'unsupervised/k-means'
	]
} satisfies ModuleMetaInput;
