<script lang="ts">
	import '../app.css';
	import 'katex/dist/katex.min.css';
	import favicon from '#lib/assets/favicon.svg';
	import { onMount } from 'svelte';
	import { markHydrated } from '#lib/ui/defer.ts';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();

	// From now on, pages reached by navigation mount their simulations step by step.
	onMount(markHydrated);
</script>

<svelte:head>
	<link rel="icon" href={favicon} />
</svelte:head>

{@render children()}
