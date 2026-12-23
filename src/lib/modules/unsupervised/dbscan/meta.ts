import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 20,
	title: { en: 'DBSCAN', de: 'DBSCAN' },
	summary: {
		en: 'Follow walkers along two curved park paths by choosing the radius and the crowd size yourself, watch density spread from point to point, and see why K-Means cuts the curves.',
		de: 'Folge Spaziergängern auf zwei gekrümmten Parkwegen, indem du Radius und Gruppengröße selbst wählst, sieh die Dichte von Punkt zu Punkt weiterwandern und verstehe, warum K-Means die Kurven zerschneidet.'
	},
	related: ['unsupervised/k-means', 'classification/knn', 'unsupervised/hierarchical']
} satisfies ModuleMetaInput;
