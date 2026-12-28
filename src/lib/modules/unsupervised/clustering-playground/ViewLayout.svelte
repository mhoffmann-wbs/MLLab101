<!--
	Shared frame of every model view: mode switch and buttons on top, an optional status line,
	the plot on the left and the readout (scoreboard, notes, small charts) on the right.
-->
<script lang="ts">
	import type { Snippet } from 'svelte';
	import { t } from '#lib/i18n/index.ts';
	import type { Lang } from '#lib/i18n/langs.ts';
	import SegmentedControl from '#lib/ui/SegmentedControl.svelte';

	let {
		mode = $bindable(),
		lang,
		controls,
		status,
		plot,
		readout
	}: {
		mode: 'manual' | 'model';
		lang: Lang;
		/** Buttons or settings next to the mode switch. */
		controls?: Snippet;
		/** Playback controls and the current-step text (shown under the controls). */
		status?: Snippet;
		plot: Snippet;
		readout: Snippet;
	} = $props();

	const modeOptions = $derived([
		{ value: 'manual' as const, label: t(lang, 'fit.manual') },
		{ value: 'model' as const, label: t(lang, 'fit.model') }
	]);
</script>

<div class="view">
	<div class="controls">
		<div class="field">
			<span class="label">{t(lang, 'fit.mode')}</span>
			<SegmentedControl label={t(lang, 'fit.mode')} options={modeOptions} bind:value={mode} />
		</div>
		{@render controls?.()}
	</div>
	{@render status?.()}
	<div class="main">
		<div class="plot">{@render plot()}</div>
		<div class="readout">{@render readout()}</div>
	</div>
</div>

<style>
	.view {
		display: grid;
		gap: 0.75rem;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		gap: 0.75rem 1.5rem;
		align-items: end;
	}
	.field {
		display: grid;
		gap: 0.25rem;
		justify-items: start;
	}
	.label {
		font-size: 0.9rem;
		color: var(--ink-2);
	}
	.main {
		display: grid;
		grid-template-columns: minmax(0, 1.5fr) minmax(220px, 1fr);
		gap: 1rem 1.5rem;
		align-items: start;
	}
	.plot {
		min-width: 0;
	}
	.readout {
		background: var(--surface-2);
		border-radius: 8px;
		padding: 0.8rem 1rem;
		display: grid;
		gap: 0.5rem;
		min-width: 0;
	}
	/* Common pieces the views put into the snippets */
	.view :global(.buttons) {
		display: flex;
		flex-wrap: wrap;
		gap: 0.4rem;
	}
	.view :global(.phase) {
		margin: 0;
		font-weight: 600;
		min-height: 1.5em;
	}
	.view :global(.hint) {
		margin: 0.4rem 0 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.view :global(.note) {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0;
	}
	.view :global(.note.strong) {
		color: var(--ink);
		font-weight: 600;
	}
	@media (max-width: 720px) {
		.main {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
