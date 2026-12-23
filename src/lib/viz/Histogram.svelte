<script lang="ts">
	import type { Bin } from './bins';
	import type { ContinuousScale } from './types';

	let {
		bins,
		xScale,
		yScale,
		color = 'var(--series-1)',
		highlight,
		highlightColor = 'var(--series-2)'
	}: {
		bins: Bin[];
		xScale: ContinuousScale;
		yScale: ContinuousScale;
		color?: string;
		highlight?: (bin: Bin) => boolean;
		highlightColor?: string;
	} = $props();

	const GAP = 2;
	const RADIUS = 2;
	const base = $derived(yScale(0));

	/** Bar with rounded top corners, anchored on the baseline. */
	function barPath(b: Bin): string {
		const left = xScale(b.x0) + GAP / 2;
		const right = xScale(b.x1) - GAP / 2;
		const top = yScale(b.count);
		const w = right - left;
		const h = base - top;
		if (w <= 0 || h <= 0) return '';
		const r = Math.min(RADIUS, w / 2, h);
		return `M${left},${base}V${top + r}Q${left},${top} ${left + r},${top}H${right - r}Q${right},${top} ${right},${top + r}V${base}Z`;
	}
</script>

{#each bins as b (b.x0)}
	<path d={barPath(b)} fill={highlight?.(b) ? highlightColor : color} />
{/each}
