import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'K-Means', de: 'K-Means' },
	summary: {
		en: 'Place depots among delivery stops, then let Lloyd’s algorithm assign and move them from where you left them, and see why restarts matter.',
		de: 'Setze Depots zwischen Lieferstopps und lass dann Lloyds Algorithmus von deiner Aufstellung aus zuordnen und verschieben. So siehst du, warum Neustarts wichtig sind.'
	},
	related: [
		'unsupervised/cluster-quality',
		'unsupervised/dbscan',
		'unsupervised/gaussian-mixture',
		'features/feature-scaling'
	]
} satisfies ModuleMetaInput;
