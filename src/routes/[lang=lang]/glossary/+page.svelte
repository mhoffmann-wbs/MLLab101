<script lang="ts">
	import { tick } from 'svelte';
	import PageMeta from '#lib/ui/PageMeta.svelte';
	import { t } from '#lib/i18n/index.ts';
	import { terms } from '#lib/glossary/terms.ts';
	import { getModule } from '#lib/modules/registry.ts';
	import { moduleHref } from '#lib/paths.ts';
	import type { PageProps } from './$types';

	let { data }: PageProps = $props();
	const lang = $derived(data.lang);

	/** Lower-case and strip accents so "uber" finds "über" and "pvalue" style searches stay forgiving. */
	const norm = (s: string) =>
		s
			.normalize('NFD')
			.replace(/\p{Diacritic}/gu, '')
			.toLowerCase();

	const sorted = $derived(
		terms
			.map((x) => ({
				...x,
				name: x.term[lang],
				text: x.definition[lang],
				haystack: norm(`${x.term[lang]} ${x.definition[lang]}`),
				letter: norm(x.term[lang]).charAt(0).toUpperCase()
			}))
			.sort((a, b) => a.name.localeCompare(b.name, lang))
	);
	const byId = $derived(new Map(sorted.map((x) => [x.id, x])));

	let query = $state('');
	const shown = $derived.by(() => {
		const words = norm(query).split(/\s+/).filter(Boolean);
		return sorted.filter((x) => words.every((w) => x.haystack.includes(w)));
	});
	const letters = $derived([...new Set(shown.map((x) => x.letter))]);
	const status = $derived(
		shown.length === 0
			? t(lang, 'glossary.none')
			: shown.length === 1
				? t(lang, 'glossary.matchesOne')
				: t(lang, 'glossary.matches', { n: shown.length })
	);
</script>

<PageMeta
	title={`${t(lang, 'glossary.title')} – MLLab101`}
	description={t(lang, 'glossary.intro')}
	{lang}
/>

<div class="wrap">
	<h1>{t(lang, 'glossary.title')}</h1>
	<p class="lead">{t(lang, 'glossary.intro')}</p>

	<div class="search">
		<label for="glossary-search">{t(lang, 'glossary.search')}</label>
		<input
			id="glossary-search"
			type="search"
			autocomplete="off"
			spellcheck="false"
			bind:value={query}
		/>
		<p class="status" role="status">{status}</p>
	</div>

	{#if letters.length}
		<nav class="letters" aria-label={t(lang, 'glossary.index')}>
			{#each letters as l (l)}
				<a href={`#letter-${l}`}>{l}</a>
			{/each}
		</nav>
	{/if}

	{#each letters as l (l)}
		<section class="group" aria-labelledby={`letter-${l}`}>
			<h2 id={`letter-${l}`} class="letter">{l}</h2>
			<dl>
				{#each shown.filter((x) => x.letter === l) as x (x.id)}
					<div class="entry panel" id={x.id}>
						<dt><a class="anchor" href={`#${x.id}`}>{x.name}</a></dt>
						<dd>
							<p class="def">{x.text}</p>
							<p class="links">
								<span class="label">{t(lang, 'glossary.explained')}:</span>
								{#each x.modules as m, i (m)}
									{@const [chapter, slug] = m.split('/')}
									{@const mod = getModule(chapter, slug)}
									{#if mod}{i ? ', ' : ''}<a href={moduleHref(lang, chapter, slug)}
											>{mod.title[lang]}</a
										>{/if}
								{/each}
							</p>
							{#if x.see?.length}
								<p class="links">
									<span class="label">{t(lang, 'glossary.see')}:</span>
									{#each x.see as s, i (s)}
										{@const other = byId.get(s)}
										{#if other}{i ? ', ' : ''}<a
												href={`#${s}`}
												onclick={async (e) => {
													// The target may be hidden by the filter: clear it first.
													if (shown.some((y) => y.id === s)) return;
													e.preventDefault();
													query = '';
													await tick();
													location.hash = s;
												}}>{other.name}</a
											>{/if}
									{/each}
								</p>
							{/if}
						</dd>
					</div>
				{/each}
			</dl>
		</section>
	{/each}
</div>

<style>
	.wrap {
		max-width: var(--content-width);
	}
	h1 {
		margin: 0.25rem 0 0.5rem;
	}
	.lead {
		font-size: 1.1rem;
		color: var(--ink-2);
	}
	.search label {
		display: block;
		font-weight: 600;
		margin-bottom: 0.3rem;
	}
	.search input {
		width: 100%;
		box-sizing: border-box;
		font: inherit;
		padding: 0.55rem 0.75rem;
		color: var(--ink);
		background: var(--surface);
		border: 1px solid var(--border);
		border-radius: 8px;
	}
	.status {
		margin: 0.4rem 0 0;
		font-size: 0.85rem;
		color: var(--muted);
	}
	.letters {
		display: flex;
		flex-wrap: wrap;
		gap: 0.35rem;
		margin: 1.25rem 0 0.5rem;
	}
	.letters a {
		display: inline-block;
		min-width: 2rem;
		box-sizing: border-box;
		padding: 0.25rem 0.5rem;
		text-align: center;
		font-weight: 600;
		text-decoration: none;
		color: var(--ink);
		background: var(--surface-2);
		border-radius: 6px;
	}
	.letters a:hover {
		background: color-mix(in srgb, var(--accent) 14%, transparent);
	}
	.letter {
		font-size: 1.1rem;
		color: var(--accent);
		margin: 1.5rem 0 0.5rem;
		scroll-margin-top: 72px;
	}
	dl {
		display: grid;
		gap: 0.75rem;
		margin: 0;
	}
	.entry {
		scroll-margin-top: 72px;
	}
	.entry:target {
		border-color: var(--accent);
	}
	dt {
		font-size: 1.1rem;
		font-weight: 700;
		margin: 0 0 0.25rem;
	}
	dt a {
		color: var(--ink);
		text-decoration: none;
	}
	dt a:hover {
		text-decoration: underline;
	}
	dd {
		margin: 0;
	}
	.def {
		margin: 0 0 0.5rem;
		color: var(--ink-2);
	}
	.links {
		margin: 0.15rem 0 0;
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.label {
		font-weight: 600;
		color: var(--ink);
	}
</style>
