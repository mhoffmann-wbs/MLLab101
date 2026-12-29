import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 50,
	title: { en: 'Embeddings', de: 'Embeddings' },
	summary: {
		en: 'Give each of twelve ingredients a point on a map so that ingredients used in the same dishes sit close, then watch the algorithm learn such a map from the recipes.',
		de: 'Gib jeder von zwölf Zutaten einen Punkt auf einer Karte, sodass Zutaten aus denselben Gerichten nah beieinander liegen, und sieh dann zu, wie der Algorithmus so eine Karte aus den Rezepten lernt.'
	},
	related: ['dimensionality-reduction/pca', 'neural-networks/backpropagation', 'features/encoding']
} satisfies ModuleMetaInput;
