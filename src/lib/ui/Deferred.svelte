<script lang="ts">
	// Mounts its content after the next paint when the page was reached by client-side navigation;
	// renders it at once on the server and on the first, hydrated page load. See defer.ts.
	import type { Snippet } from 'svelte';
	import { enqueue, shouldDefer } from './defer.ts';

	let { children }: { children: Snippet } = $props();

	let ready = $state(!shouldDefer());

	$effect(() => {
		if (ready) return;
		let alive = true;
		enqueue(() => {
			if (alive) ready = true;
		});
		return () => {
			alive = false;
		};
	});
</script>

{#if ready}
	{@render children()}
{:else}
	<div class="panel placeholder" aria-hidden="true"></div>
{/if}

<style>
	.placeholder {
		min-height: 24rem;
		margin: 1.5rem 0;
	}
</style>
