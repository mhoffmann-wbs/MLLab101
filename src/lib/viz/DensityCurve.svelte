<script lang="ts">
	import { area, line } from 'd3';
	import type { ContinuousScale } from './types';

	export interface Shade {
		from: number;
		to: number;
		color?: string;
		label?: string;
	}

	let {
		fn,
		xScale,
		yScale,
		from,
		to,
		samples = 200,
		color = 'var(--series-1)',
		fill = false,
		fillOpacity = 0.1,
		shade = []
	}: {
		fn: (x: number) => number;
		xScale: ContinuousScale;
		yScale: ContinuousScale;
		/** Default: lower end of the x domain. */
		from?: number;
		/** Default: upper end of the x domain. */
		to?: number;
		samples?: number;
		color?: string;
		/** Light fill under the whole curve. */
		fill?: boolean;
		fillOpacity?: number;
		/** Regions filled under the curve; ±Infinity bounds are clamped to the domain. */
		shade?: Shade[];
	} = $props();

	type Pt = [number, number];

	const dom = $derived.by(() => {
		const [a, b] = xScale.domain();
		return [Math.min(a, b), Math.max(a, b)] as Pt;
	});
	const lo = $derived(Math.max(dom[0], from ?? dom[0]));
	const hi = $derived(Math.min(dom[1], to ?? dom[1]));

	function sample(a: number, b: number): Pt[] {
		if (!(b > a)) return [];
		const n = Math.max(2, Math.round((samples * (b - a)) / Math.max(hi - lo, 1e-9)));
		return Array.from({ length: n + 1 }, (_, i) => {
			const x = a + ((b - a) * i) / n;
			return [x, fn(x)] as Pt;
		});
	}

	const base = $derived(yScale(0));
	const toLine = $derived(
		line<Pt>()
			.x((p) => xScale(p[0]))
			.y((p) => yScale(p[1]))
	);
	const toArea = $derived(
		area<Pt>()
			.x((p) => xScale(p[0]))
			.y0(base)
			.y1((p) => yScale(p[1]))
	);

	const pts = $derived(sample(lo, hi));
	const regions = $derived(
		shade.map((s) => {
			const a = Math.max(lo, s.from);
			const b = Math.min(hi, s.to);
			return { ...s, d: toArea(sample(a, b)) ?? '', a, b };
		})
	);
</script>

{#if fill}<path d={toArea(pts)} fill={color} fill-opacity={fillOpacity} />{/if}
{#each regions as r, i (i)}
	{#if r.d}
		<path d={r.d} fill={r.color ?? 'var(--series-2)'} fill-opacity={0.45} />
		{#if r.label}
			<text x={xScale((r.a + r.b) / 2)} y={base - 6} text-anchor="middle" class="shade-label"
				>{r.label}</text
			>
		{/if}
	{/if}
{/each}
<path d={toLine(pts) ?? ''} fill="none" stroke={color} stroke-width={2} stroke-linejoin="round" />

<style>
	.shade-label {
		font-size: 12px;
		fill: var(--ink-2);
	}
</style>
