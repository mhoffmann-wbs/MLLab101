// Writes the data sets that the Python snippets download from `static/data/` as CSV: the
// high-dimensional t-SNE shapes ("What the map hides") and BIRCH's 2,000 lightning strikes.
// Run: node scripts/gen_tsne_shapes.ts
import { writeFileSync } from 'node:fs';
import { SHAPE_CSV, shapeCsv, tsneShapes, STRIKES_CSV, strikesCsv } from '#lib/data/clusters.ts';

for (const [key, file] of Object.entries(SHAPE_CSV)) {
	writeFileSync(`static/data/${file}`, shapeCsv(tsneShapes[key as keyof typeof SHAPE_CSV]));
	console.log(`static/data/${file}`);
}
writeFileSync(`static/data/${STRIKES_CSV}`, strikesCsv());
console.log(`static/data/${STRIKES_CSV}`);
