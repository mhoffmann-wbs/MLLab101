import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 15,
	title: { en: 'Judging clusters', de: 'Cluster bewerten' },
	summary: {
		en: 'Paint your own grouping, drag points and whole groups, and watch inertia, the silhouette and two more scores react: where they agree, where they disagree, where you can beat K-Means and what none of them can see.',
		de: 'Mal deine eigene Gruppierung, zieh Punkte und ganze Gruppen und sieh, wie Inertia, Silhouette und zwei weitere Maße reagieren: wo sie sich einig sind, wo nicht, wo du K-Means schlagen kannst und was keines von ihnen sieht.'
	},
	related: ['clustering/k-means', 'clustering/clustering-playground', 'clustering/hierarchical']
} satisfies ModuleMetaInput;
