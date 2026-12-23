<!--
	"You vs. the algorithm": your model's score next to the fitted model's score, as bars.
	Used by every module that has a manual mode. Lower is better unless `higherIsBetter`.
-->
<script lang="ts">
	import { currentLang, t } from '#lib/i18n/index.ts';

	let {
		metric,
		yours,
		yoursLabel,
		yoursColor = 'var(--series-3)',
		best,
		bestLabel,
		matchedText,
		showGap = true,
		format,
		higherIsBetter = false,
		tolerance = 0.005
	}: {
		/** Name of the score, e.g. "MSE" or "Accuracy". */
		metric: string;
		yours: number;
		/** Label of the first bar; defaults to "Your model". */
		yoursLabel?: string;
		/** Colour of the first bar: series-3 for your model, series-2 while it shows the algorithm. */
		yoursColor?: string;
		/** The fitted model's score; null hides its bar (e.g. before the model was fitted). */
		best: number | null;
		/** Label of the second bar; defaults to "Fitted model" (e.g. "Algorithm" for a model without a fit). */
		bestLabel?: string;
		/** Note shown when yours matches; defaults to "You matched the algorithm!"; '' hides it. */
		matchedText?: string;
		/** false hides the "Gap to the fit" note, e.g. when the metric is itself a distance. */
		showGap?: boolean;
		format: (v: number) => string;
		higherIsBetter?: boolean;
		/** Relative gap below which yours counts as matching the fit. */
		tolerance?: number;
	} = $props();

	const lang = $derived(currentLang());
	const max = $derived(Math.max(Math.abs(yours), Math.abs(best ?? 0), 1e-12));
	const gap = $derived(best === null ? null : higherIsBetter ? best - yours : yours - best);
	const matched = $derived(
		gap !== null && best !== null && gap <= tolerance * Math.max(Math.abs(best), 1e-12)
	);
</script>

<div class="score tabular" role="status">
	<div class="metric">{metric}</div>
	<div class="row">
		<span>{yoursLabel ?? t(lang, 'fit.yours')}</span><strong>{format(yours)}</strong>
		<div class="bar">
			<div
				class="fill"
				style:width="{(Math.abs(yours) / max) * 100}%"
				style:background={yoursColor}
			></div>
		</div>
	</div>
	{#if best !== null}
		<div class="row">
			<span>{bestLabel ?? t(lang, 'fit.best')}</span><strong>{format(best)}</strong>
			<div class="bar">
				<div class="fill best" style:width="{(Math.abs(best) / max) * 100}%"></div>
			</div>
		</div>
		{#if matched ? matchedText !== '' : showGap}
			<p class="note" class:good={matched}>
				{matched
					? (matchedText ?? t(lang, 'fit.matched'))
					: `${t(lang, 'fit.gap')}: ${format(Math.max(0, gap ?? 0))}`}
			</p>
		{/if}
	{/if}
</div>

<style>
	.score {
		display: grid;
		gap: 0.35rem;
	}
	.metric {
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	.row {
		display: grid;
		grid-template-columns: 1fr auto;
		gap: 0.1rem 0.75rem;
		font-size: 0.9rem;
	}
	.bar {
		grid-column: 1 / -1;
		height: 8px;
		border-radius: 4px;
		background: var(--grid);
		overflow: hidden;
	}
	.fill {
		height: 100%;
	}
	.fill.best {
		background: var(--series-2);
	}
	.note {
		font-size: 0.85rem;
		color: var(--ink-2);
		margin: 0.1rem 0 0;
	}
	.note.good {
		color: var(--ink);
		font-weight: 600;
	}
</style>
