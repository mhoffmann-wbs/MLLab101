<!--
	Buttons for a `Stepper`: back to start, previous, play/pause, next, to end, plus a scrubber and
	"Step i of n". Disabled until a path is loaded.
-->
<script lang="ts">
	import { currentLang, t } from '#lib/i18n/index.ts';
	import type { Stepper } from './stepper.svelte.ts';

	let { stepper }: { stepper: Stepper } = $props();

	const lang = $derived(currentLang());
	const empty = $derived(stepper.length < 2);
	const id = $props.id();
</script>

<div class="play" role="group" aria-label={t(lang, 'controls.steps')}>
	<div class="buttons">
		<button
			type="button"
			onclick={() => stepper.seek(0)}
			disabled={empty || stepper.index === 0}
			aria-label={t(lang, 'controls.toStart')}
			title={t(lang, 'controls.toStart')}>⏮</button
		>
		<button
			type="button"
			onclick={() => stepper.step(-1)}
			disabled={empty || stepper.index === 0}
			aria-label={t(lang, 'controls.prev')}
			title={t(lang, 'controls.prev')}>←</button
		>
		<button type="button" class="primary" onclick={() => stepper.toggle()} disabled={empty}>
			{stepper.playing ? `❚❚ ${t(lang, 'controls.pause')}` : `▶ ${t(lang, 'controls.play')}`}
		</button>
		<button
			type="button"
			onclick={() => stepper.step(1)}
			disabled={empty || stepper.atEnd}
			aria-label={t(lang, 'controls.next')}
			title={t(lang, 'controls.next')}>→</button
		>
		<button
			type="button"
			onclick={() => stepper.seek(stepper.last)}
			disabled={empty || stepper.atEnd}
			aria-label={t(lang, 'controls.toEnd')}
			title={t(lang, 'controls.toEnd')}>⏭</button
		>
	</div>
	<label class="scrub" for={id}>
		<span class="count tabular">
			{t(lang, 'controls.stepOf', { i: stepper.index, n: stepper.last })}
		</span>
		<input
			{id}
			type="range"
			min="0"
			max={stepper.last}
			step="1"
			value={stepper.index}
			disabled={empty}
			oninput={(e) => stepper.seek(Number(e.currentTarget.value))}
		/>
	</label>
</div>

<style>
	.play {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 0.5rem 1rem;
	}
	.buttons {
		display: flex;
		gap: 0.3rem;
	}
	button {
		font: 600 0.9rem var(--font);
		padding: 0.35rem 0.7rem;
		border-radius: 8px;
		border: 1px solid var(--border);
		background: var(--surface-2);
		color: var(--ink);
		cursor: pointer;
		min-width: 2.4rem;
	}
	button:hover:not(:disabled) {
		border-color: var(--accent);
	}
	button:disabled {
		opacity: 0.5;
		cursor: default;
	}
	button.primary {
		background: var(--accent-fill);
		border-color: var(--accent-fill);
		color: var(--accent-ink);
		min-width: 7rem;
	}
	.scrub {
		display: grid;
		gap: 0.15rem;
		flex: 1 1 10rem;
		min-width: 8rem;
	}
	.count {
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	input[type='range'] {
		width: 100%;
		accent-color: var(--accent);
	}
</style>
