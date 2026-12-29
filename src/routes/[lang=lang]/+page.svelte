<script lang="ts">
	import PageMeta from '#lib/ui/PageMeta.svelte';
	import Tile from '#lib/ui/Tile.svelte';
	import ChapterArt from '#lib/ui/ChapterArt.svelte';
	import { t } from '#lib/i18n/index.ts';
	import { partsWithChapters } from '#lib/modules/chapters.ts';
	import { modulesOf } from '#lib/modules/registry.ts';
	import { learningPaths, pathModules } from '#lib/modules/learningPaths.ts';
	import { chapterHref, glossaryHref, moduleHref } from '#lib/paths.ts';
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
	<p class="glossary-link"><a href={glossaryHref(lang)}>{t(lang, 'home.glossary')} →</a></p>
</section>

{#each partsWithChapters as part (part.id)}
	<section class="part" aria-labelledby="part-{part.id}">
		<h2 id="part-{part.id}" class="part-title">{part.title[lang]}</h2>
		<ol class="tile-grid">
			{#each part.chapters as c (c.id)}
				{@const n = modulesOf(c.id).length}
				<li>
					<Tile href={chapterHref(lang, c.id)}>
						{#snippet art()}<ChapterArt chapter={c.id} />{/snippet}
						<span class="num">{c.number}</span>
						<h3>{c.title[lang]}</h3>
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
	</section>
{/each}

<section class="paths" aria-labelledby="paths-title">
	<h2 id="paths-title" class="paths-title">{t(lang, 'home.paths')}</h2>
	<p class="paths-intro">{t(lang, 'home.pathsIntro')}</p>
	<ul class="path-grid">
		{#each learningPaths as p (p.id)}
			{@const mods = pathModules(p)}
			<li class="path panel">
				<h3>{p.title[lang]}</h3>
				<p class="summary">{p.summary[lang]}</p>
				<ol class="steps">
					{#each mods as m (m.chapter + '/' + m.slug)}
						<li><a href={moduleHref(lang, m.chapter, m.slug)}>{m.title[lang]}</a></li>
					{/each}
				</ol>
				<p class="count">{t(lang, 'chapter.count', { n: mods.length })}</p>
			</li>
		{/each}
	</ul>
</section>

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
	.hero .glossary-link {
		margin: 1.5rem 0 0;
	}
	.paths {
		margin-top: 3.5rem;
	}
	.paths-title {
		font-size: 1.6rem;
		margin: 0 0 0.5rem;
	}
	.paths-intro {
		max-width: var(--content-width);
		color: var(--ink-2);
		margin: 0 0 1.5rem;
	}
	.path-grid {
		list-style: none;
		margin: 0;
		padding: 0;
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(min(100%, 19rem), 1fr));
		gap: 1rem;
	}
	.path {
		display: flex;
		flex-direction: column;
		padding: 1.1rem 1.25rem;
	}
	.part + .part {
		margin-top: 2.25rem;
	}
	.part-title {
		font-size: 0.85rem;
		font-weight: 700;
		letter-spacing: 0.06em;
		text-transform: uppercase;
		color: var(--ink-2);
		margin: 0 0 0.85rem;
	}
	.path h3 {
		font-size: 1.1rem;
		margin: 0 0 0.35rem;
	}
	.summary {
		color: var(--ink-2);
		font-size: 0.95rem;
		margin: 0 0 0.75rem;
	}
	.steps {
		counter-reset: step;
		list-style: none;
		margin: 0 0 0.75rem;
		padding: 0;
		display: grid;
		gap: 0.3rem;
	}
	.steps li {
		counter-increment: step;
		display: flex;
		gap: 0.6rem;
		align-items: baseline;
	}
	.steps li::before {
		content: counter(step);
		flex: none;
		width: 1.5rem;
		height: 1.5rem;
		border-radius: 50%;
		border: 1px solid var(--border);
		display: inline-grid;
		place-items: center;
		font-size: 0.8rem;
		font-weight: 700;
		color: var(--ink-2);
	}
	.count {
		margin: auto 0 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.num {
		font-size: 0.85rem;
		font-weight: 700;
		color: var(--accent);
	}
	.tile-grid h3 {
		font-size: 1.2rem;
		margin: 0.25rem 0 0.5rem;
	}
</style>
