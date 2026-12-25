import type { ModuleMetaInput } from '#lib/modules/registry.ts';

export default {
	order: 10,
	title: { en: 'Training curves and early stopping', de: 'Lernkurven und frühes Stoppen' },
	summary: {
		en: 'Watch a network learn 60 tidal-flat spots until it memorises their noise, stop the run at the right epoch yourself, then see how early stopping with patience decides.',
		de: 'Sieh einem Netz zu, wie es 60 Wattstellen lernt, bis es ihr Rauschen auswendig kann, stoppe den Lauf selbst bei der richtigen Epoche und sieh dann, wie frühes Stoppen mit Geduld entscheidet.'
	},
	related: ['neural-networks/mlp-digits', 'neural-networks/optimizers', 'evaluation/bias-variance']
} satisfies ModuleMetaInput;
