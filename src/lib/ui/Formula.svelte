<script lang="ts">
	import katex from 'katex';

	/** Pass TeX as a JS string, e.g. tex={String.raw`\bar{x}`}, so Svelte doesn't read the braces. */
	let { tex, inline = false }: { tex: string; inline?: boolean } = $props();

	const html = $derived(katex.renderToString(tex, { displayMode: !inline, throwOnError: false }));
</script>

{#if inline}
	<!-- eslint-disable-next-line svelte/no-at-html-tags -->
	<span>{@html html}</span>
{:else}
	<!-- eslint-disable-next-line svelte/no-at-html-tags -->
	<div class="formula">{@html html}</div>
{/if}

<style>
	.formula {
		overflow-x: auto;
		overflow-y: hidden;
		padding: 0.25rem 0;
	}
</style>
