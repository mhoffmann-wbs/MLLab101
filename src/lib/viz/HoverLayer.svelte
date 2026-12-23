<script lang="ts">
	import type { InvertibleScale } from './types';

	let {
		xScale,
		innerWidth,
		innerHeight,
		x = $bindable(null)
	}: {
		xScale: InvertibleScale;
		innerWidth: number;
		innerHeight: number;
		/** Data-space x under the pointer; null when it is outside. */
		x?: number | null;
	} = $props();

	function move(e: PointerEvent) {
		const box = (e.currentTarget as SVGRectElement).getBoundingClientRect();
		if (box.width === 0) return;
		x = xScale.invert(((e.clientX - box.left) / box.width) * innerWidth);
	}
</script>

<!-- touch-action keeps vertical page scroll working on touch while horizontal drags scrub -->
<rect
	width={innerWidth}
	height={innerHeight}
	fill="transparent"
	role="presentation"
	style="touch-action: pan-y"
	onpointerdown={move}
	onpointermove={move}
	onpointerleave={() => (x = null)}
	onpointercancel={() => (x = null)}
	onpointerup={(e) => e.pointerType !== 'mouse' && (x = null)}
/>
