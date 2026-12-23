<script lang="ts" module>
	export interface LegendItem {
		label: string;
		color: string;
		/** Dashed line sample (for reference lines). */
		dashed?: boolean;
		/** 'line' (default) for lines/curves, 'swatch' for filled areas and bars, 'dot' for point marks, 'ring' for hollow (e.g. excluded) points. */
		kind?: 'line' | 'swatch' | 'dot' | 'ring';
		/** Fill opacity for swatches, to match a translucent area in the chart. */
		opacity?: number;
	}
</script>

<script lang="ts">
	let { items }: { items: LegendItem[] } = $props();
</script>

<ul class="legend">
	{#each items as item (item.label)}
		<li>
			<svg width="18" height="12" aria-hidden="true">
				{#if item.kind === 'swatch'}
					<rect
						x="1"
						y="1"
						width="16"
						height="10"
						rx="2"
						fill={item.color}
						fill-opacity={item.opacity ?? 1}
					/>
				{:else if item.kind === 'dot'}
					<circle cx="9" cy="6" r="4" fill={item.color} />
				{:else if item.kind === 'ring'}
					<circle cx="9" cy="6" r="4" fill="none" stroke={item.color} stroke-width="1.5" />
				{:else}
					<line
						x1="0"
						x2="18"
						y1="6"
						y2="6"
						stroke={item.color}
						stroke-width="2.5"
						stroke-dasharray={item.dashed ? '4 3' : undefined}
					/>
				{/if}
			</svg>
			<span>{item.label}</span>
		</li>
	{/each}
</ul>

<style>
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1rem;
		list-style: none;
		margin: 0;
		padding: 0;
		font-size: 0.85rem;
		color: var(--ink-2);
	}
	li {
		display: flex;
		align-items: center;
		gap: 0.4rem;
	}
</style>
