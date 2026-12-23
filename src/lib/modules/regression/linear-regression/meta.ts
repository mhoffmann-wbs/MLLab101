import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'Linear regression by hand', de: 'Lineare Regression von Hand' },
	summary: {
		en: 'Drag a line through apartment rents, watch the squared errors shrink, then let gradient descent find the best line from where you left it.',
		de: 'Zieh eine Gerade durch Wohnungsmieten, sieh die quadrierten Fehler schrumpfen und lass dann den Gradientenabstieg von deiner Geraden aus die beste finden.'
	},
	related: [
		'regression/loss-surface',
		'regression/multiple-regression',
		'classification/logistic-regression'
	]
} satisfies ModuleMetaInput;
