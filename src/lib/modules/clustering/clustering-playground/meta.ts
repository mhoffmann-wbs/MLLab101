import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 60,
	title: { en: 'Clustering playground', de: 'Clustering-Spielplatz' },
	summary: {
		en: 'Pick a shape (blobs, a smiley, rings, moons or your own drawing), add noise and run seven clustering models side by side. Then open one and try it yourself.',
		de: 'Wähle eine Form (Wolken, ein Smiley, Ringe, Monde oder deine eigene Zeichnung), füge Rauschen hinzu und lass sieben Clustering-Modelle nebeneinander laufen. Dann öffne eines und probier es selbst aus.'
	},
	related: [
		'clustering/k-means',
		'clustering/dbscan',
		'clustering/hierarchical',
		'clustering/gaussian-mixture',
		'clustering/birch'
	]
} satisfies ModuleMetaInput;
