<!-- Source and licence of the digit images, at the end of every module that shows them. -->
<script lang="ts">
	import { currentLang } from '#lib/i18n/index.ts';

	const LICENCE = 'https://creativecommons.org/licenses/by-sa/3.0/';
	const SOURCE = 'https://www.openml.org/d/554';
	const text = {
		en: {
			before: 'Digit images: a selection from the ',
			db: 'MNIST database',
			after:
				' by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, shrunk to 14×14 pixels, used under ',
			end: '. The selection is shared under the same licence.'
		},
		de: {
			before: 'Ziffernbilder: eine Auswahl aus der ',
			db: 'MNIST-Datenbank',
			after:
				' von Yann LeCun, Corinna Cortes und Christopher J. C. Burges, verkleinert auf 14×14 Pixel, verwendet unter ',
			end: '. Die Auswahl steht unter derselben Lizenz.'
		}
	};
	const L = $derived(text[currentLang()]);
</script>

<p class="credit">
	{L.before}<a href={SOURCE}>{L.db}</a>{L.after}<a href={LICENCE}>CC BY-SA 3.0</a>{L.end}
</p>

<style>
	.credit {
		font-size: 0.8rem;
		color: var(--ink-2);
		margin-top: 2rem;
	}
</style>
