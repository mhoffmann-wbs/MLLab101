<script lang="ts">
	import PageMeta from '#lib/ui/PageMeta.svelte';
	import Tile from '#lib/ui/Tile.svelte';
	import ChapterArt from '#lib/ui/ChapterArt.svelte';
	import { t } from '#lib/i18n/index.ts';
	import { chapters } from '#lib/modules/chapters.ts';
	import { modulesOf } from '#lib/modules/registry.ts';
	import { chapterHref } from '#lib/paths.ts';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();
	const lang = $derived(data.lang);
</script>

<PageMeta
	title={`MLLab101 – ${t(lang, 'site.tagline')}`}
	description={t(lang, 'site.intro')}
	{lang}
/>

<section class="hero">
	<h1>{t(lang, 'site.tagline')}</h1>
	<p>{t(lang, 'site.intro')}</p>
</section>

<ol class="tile-grid">
	{#each chapters as c (c.id)}
		{@const n = modulesOf(c.id).length}
		<li>
			<Tile href={chapterHref(lang, c.id)}>
				{#snippet art()}<ChapterArt chapter={c.id} />{/snippet}
				<span class="num">{c.number}</span>
				<h2>{c.title[lang]}</h2>
				<p>{c.summary[lang]}</p>
				{#snippet meta()}
					{n === 0
						? t(lang, 'chapter.comingSoon')
						: n === 1
							? t(lang, 'chapter.countOne')
							: t(lang, 'chapter.count', { n })}
				{/snippet}
			</Tile>
		</li>
	{/each}
</ol>

<style>
	.hero {
		max-width: var(--content-width);
		margin-bottom: 2.5rem;
	}
	.hero h1 {
		font-size: clamp(1.8rem, 4vw, 2.6rem);
		margin: 0.5rem 0 0.75rem;
	}
	.hero p {
		font-size: 1.15rem;
		color: var(--ink-2);
		margin: 0;
	}
	.num {
		font-size: 0.85rem;
		font-weight: 700;
		color: var(--accent);
	}
	h2 {
		font-size: 1.2rem;
		margin: 0.25rem 0 0.5rem;
	}
</style>
