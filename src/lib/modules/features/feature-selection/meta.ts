import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 40,
	title: { en: 'Feature selection', de: 'Feature-Auswahl' },
	summary: {
		en: 'Switch columns on and off and watch the training error fall while cross-validation turns around. Let forward selection choose, and open the locked test set only at the end.',
		de: 'Schalte Spalten an und aus und sieh, wie der Trainingsfehler fällt, während die Kreuzvalidierung umkehrt. Lass die Vorwärtsauswahl wählen und öffne das gesperrte Testset erst ganz am Ende.'
	},
	related: ['regression/ridge-lasso', 'evaluation/cross-validation', 'time-series/lag-features']
} satisfies ModuleMetaInput;
