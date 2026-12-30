// Writes the high-dimensional t-SNE shapes ("What the map hides") as CSV for the Python snippets.
// Run: node scripts/gen_tsne_shapes.ts
import { writeFileSync } from 'node:fs';
import { SHAPE_CSV, shapeCsv, tsneShapes } from '#lib/data/clusters.ts';

for (const [key, file] of Object.entries(SHAPE_CSV)) {
	writeFileSync(`static/data/${file}`, shapeCsv(tsneShapes[key as keyof typeof SHAPE_CSV]));
	console.log(`static/data/${file}`);
}
