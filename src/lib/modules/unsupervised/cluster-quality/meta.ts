import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 15,
	title: { en: 'Judging clusters', de: 'Cluster bewerten' },
	summary: {
		en: 'Drag points and whole groups and watch inertia, the silhouette and two more scores react: where they agree, where they disagree, and what none of them can see.',
		de: 'Zieh Punkte und ganze Gruppen und sieh, wie Inertia, Silhouette und zwei weitere Maße reagieren: wo sie sich einig sind, wo nicht und was keines von ihnen sieht.'
	},
	related: [
		'unsupervised/k-means',
		'unsupervised/clustering-playground',
		'unsupervised/hierarchical'
	]
} satisfies ModuleMetaInput;
