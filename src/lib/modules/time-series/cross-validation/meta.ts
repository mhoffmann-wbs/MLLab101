import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 70,
	title: { en: 'Time series cross-validation', de: 'Kreuzvalidierung für Zeitreihen' },
	summary: {
		en: 'Cut the bike-rental series yourself and see how the score depends on where you cut, then let time-ordered folds average that luck away, without ever training on the future.',
		de: 'Schneide die Fahrradverleih-Reihe selbst und sieh, wie der Fehler davon abhängt, wo du schneidest. Dann mitteln zeitlich geordnete Folds das Glück weg, ohne je auf der Zukunft zu trainieren.'
	},
	related: ['time-series/baselines', 'time-series/lag-features', 'evaluation/cross-validation']
} satisfies ModuleMetaInput;
