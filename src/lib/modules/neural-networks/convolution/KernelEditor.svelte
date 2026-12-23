<!-- The 3×3 kernel as nine number fields (step 0.5, −8 … 8). -->
<script lang="ts">
	import type { Grid } from '#lib/ml/conv.ts';

	let {
		kernel,
		label,
		cellName,
		readonly = false,
		format = (v: number) => String(v),
		onchange
	}: {
		kernel: Grid;
		label: string;
		cellName: (r: number, c: number) => string;
		readonly?: boolean;
		format?: (v: number) => string;
		onchange?: (r: number, c: number, v: number) => void;
	} = $props();

	function commit(e: Event, r: number, c: number) {
		const el = e.currentTarget as HTMLInputElement;
		const v = Number(el.value.replace(',', '.'));
		if (el.value.trim() === '' || !Number.isFinite(v)) {
			el.value = String(kernel[r][c]);
			return;
		}
		onchange?.(r, c, Math.min(8, Math.max(-8, v)));
	}
</script>

<div class="kernel" role="group" aria-label={label}>
	{#each kernel as row, r (r)}
		{#each row as v, c (c)}
			{#if readonly}
				<output class="k tabular" aria-label={`${cellName(r, c)}: ${format(v)}`}>{format(v)}</output
				>
			{:else}
				<input
					class="k tabular"
					type="number"
					min="-8"
					max="8"
					step="0.5"
					value={v}
					aria-label={cellName(r, c)}
					onchange={(e) => commit(e, r, c)}
				/>
			{/if}
		{/each}
	{/each}
</div>

<style>
	.kernel {
		display: grid;
		grid-template-columns: repeat(3, 4.2rem);
		gap: 0.3rem;
	}
	.k {
		width: 100%;
		box-sizing: border-box;
		padding: 0.35rem 0.3rem;
		text-align: center;
		font: inherit;
		font-weight: 600;
		color: var(--ink);
		background: var(--surface);
		border: 1px solid var(--border);
		border-radius: 6px;
	}
	input.k:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 1px;
		border-color: var(--accent);
	}
	output.k {
		background: var(--surface-2);
		display: block;
	}
</style>
