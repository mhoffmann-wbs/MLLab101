import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 30,
	title: { en: 'Multiple regression', de: 'Multiple Regression' },
	summary: {
		en: 'Add a second feature, the distance to the centre, and watch the size slope change: the line you knew was hiding an effect.',
		de: 'Nimm ein zweites Merkmal dazu, die Entfernung zum Zentrum, und sieh, wie sich die Steigung der Größe ändert: Die bekannte Gerade hat einen Effekt versteckt.'
	},
	related: [
		'features/encoding',
		'regression/ridge-lasso',
		'features/feature-selection',
		'explainability/misleading-coefficients'
	]
} satisfies ModuleMetaInput;
