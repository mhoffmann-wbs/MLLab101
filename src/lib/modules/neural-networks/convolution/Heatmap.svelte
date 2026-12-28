<!--
	A grid of coloured cells. 'grey' is for pixels, 'div' for signed values (orange positive, blue
	negative, with the sign in the number), 'pos' for non-negative ones. Interactive maps make every
	cell a button so the computation behind it can be shown on hover and on keyboard focus.
-->
<script lang="ts">
	import type { Grid } from '#lib/ml/conv.ts';

	let {
		grid,
		kind,
		max = 1,
		label,
		numbers = false,
		format = (v: number) => String(v),
		cellLabel,
		interactive = false,
		hot = () => false,
		active = null,
		onhover
	}: {
		grid: Grid;
		kind: 'grey' | 'div' | 'pos';
		/** Value that gets the strongest colour. */
		max?: number;
		label: string;
		numbers?: boolean;
		format?: (v: number) => string;
		/** Accessible name of a cell. */
		cellLabel?: (r: number, c: number, v: number) => string;
		interactive?: boolean;
		/** Cells that belong to the highlighted window. */
		hot?: (r: number, c: number) => boolean;
		active?: { r: number; c: number } | null;
		onhover?: (cell: { r: number; c: number } | null) => void;
	} = $props();

	const cols = $derived(grid[0]?.length ?? 0);
	const bg = (v: number) => {
		const a = Math.min(1, Math.abs(v) / (max || 1));
		if (kind === 'grey')
			return `color-mix(in srgb, var(--ink) ${(a * 100).toFixed(0)}%, var(--surface))`;
		const colour = v < 0 ? 'var(--series-1)' : 'var(--series-2)';
		return `color-mix(in srgb, ${colour} ${(a * 42).toFixed(0)}%, var(--surface))`;
	};
</script>

<div class="map" role="group" aria-label={label} style:--cols={cols}>
	{#each grid as row, r (r)}
		{#each row as v, c (c)}
			{@const name = cellLabel ? cellLabel(r, c, v) : format(v)}
			{#if interactive}
				<button
					type="button"
					class="cell"
					class:hot={hot(r, c)}
					class:active={active?.r === r && active?.c === c}
					style:background={bg(v)}
					title={name}
					aria-label={name}
					onpointerenter={() => onhover?.({ r, c })}
					onpointerleave={() => onhover?.(null)}
					onfocus={() => onhover?.({ r, c })}
					onblur={() => onhover?.(null)}
				>
					{#if numbers}{format(v)}{/if}
				</button>
			{:else}
				<div
					class="cell"
					class:hot={hot(r, c)}
					class:active={active?.r === r && active?.c === c}
					style:background={bg(v)}
					title={name}
				>
					{#if numbers}{format(v)}{/if}
				</div>
			{/if}
		{/each}
	{/each}
</div>

<style>
	.map {
		display: grid;
		grid-template-columns: repeat(var(--cols), minmax(0, 1fr));
		gap: 1px;
		background: var(--border);
		border: 1px solid var(--border);
		width: 100%;
		max-width: calc(var(--cols) * 2.4rem);
		container-type: inline-size;
	}
	.cell {
		aspect-ratio: 1;
		display: grid;
		place-items: center;
		padding: 0;
		margin: 0;
		border: 0;
		border-radius: 0;
		font: inherit;
		/* the numbers shrink with the cells: a 12×12 map needs smaller print than a 6×6 one */
		font-size: clamp(0.38rem, calc(100cqw / var(--cols) / 3.4), 0.72rem);
		color: var(--ink);
		line-height: 1;
		min-width: 0;
		overflow: hidden;
		cursor: default;
	}
	button.cell {
		cursor: pointer;
	}
	.hot {
		outline: 2px solid var(--series-3);
		outline-offset: -2px;
		z-index: 1;
	}
	.active {
		outline: 3px solid var(--ink);
		outline-offset: -3px;
		z-index: 2;
	}
	button.cell:focus-visible {
		outline: 3px solid var(--ink);
		outline-offset: -3px;
		z-index: 3;
	}
</style>
