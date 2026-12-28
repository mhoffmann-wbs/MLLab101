/** Strings shared by the model views of the playground. */
export const viewText = {
	en: {
		ari: 'Agreement with the shape (ARI)',
		silhouette: 'Silhouette',
		ariNote:
			'Adjusted Rand index against the parts of the shape (added noise counts as one more part): 1 = exactly the parts, 0 = no better than chance.',
		silhouetteNote:
			'This data has no parts to recover, so the score is the silhouette: 1 = tight, well-separated clusters, 0 = overlapping (noise points left out).',
		yours: 'Yours',
		algorithm: 'Algorithm'
	},
	de: {
		ari: 'Übereinstimmung mit der Form (ARI)',
		silhouette: 'Silhouette',
		ariNote:
			'Adjusted Rand Index gegenüber den Teilen der Form (hinzugefügtes Rauschen zählt als ein weiterer Teil): 1 = genau die Teile, 0 = nicht besser als Zufall.',
		silhouetteNote:
			'Diese Daten haben keine Teile, die man wiederfinden könnte, daher ist die Bewertung die Silhouette: 1 = kompakte, klar getrennte Cluster, 0 = überlappend (Rauschpunkte ausgenommen).',
		yours: 'Deins',
		algorithm: 'Algorithmus'
	}
};

/** Replace `{name}` placeholders. */
export const fill = (s: string, vars: Record<string, string | number>) =>
	s.replace(/\{(\w+)\}/g, (_, key) => String(vars[key]));
