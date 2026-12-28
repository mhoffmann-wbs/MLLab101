<!-- One line that explains the score shown on the scoreboard. -->
<script lang="ts">
	import type { Lang } from '#lib/i18n/langs.ts';
	import { viewText } from './viewText.ts';

	let { kind, lang }: { kind: 'ari' | 'silhouette'; lang: Lang } = $props();
</script>

<p class="note">{kind === 'ari' ? viewText[lang].ariNote : viewText[lang].silhouetteNote}</p>

<style>
	.note {
		font-size: 0.8rem;
		color: var(--ink-2);
		margin: 0;
	}
</style>
