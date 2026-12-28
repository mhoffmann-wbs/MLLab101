<!--
	A side×side canvas (14×14 by default, like the digits) for pixel values 0-16. Paint with mouse, finger or pen:
	a soft round pen (brush.ts) inks about two pixels wide with grey edges. Keyboard: arrow keys move the cursor,
	Space or Enter toggles the cell between 0 and 16.
-->
<script lang="ts">
	import { DIGIT_SIDE } from '#lib/data/digits.ts';
	import { stroke } from './brush.ts';

	let {
		pixels,
		onchange,
		erase = false,
		label,
		hint,
		cellName,
		side = DIGIT_SIDE,
		size = 224
	}: {
		pixels: readonly number[];
		/** Called with a new array whenever the drawing changes. */
		onchange: (next: number[]) => void;
		erase?: boolean;
		label: string;
		hint: string;
		/** Spoken name of the cell under the keyboard cursor. */
		cellName: (row: number, col: number, v: number) => string;
		side?: number;
		size?: number;
	} = $props();

	const hintId = $props.id();
	let cursor = $state(0);
	let last: [number, number] | null = null;
	let svg: SVGSVGElement;

	function paint(cx: number, cy: number) {
		const r = svg.getBoundingClientRect();
		const x = ((cx - r.left) / r.width) * side;
		const y = ((cy - r.top) / r.height) * side;
		if (x < 0 || x > side || y < 0 || y > side) {
			last = null;
			return;
		}
		const at: [number, number] = [x, y];
		onchange(stroke(pixels, side, last, at, erase));
		last = at;
		cursor = Math.min(side - 1, Math.floor(y)) * side + Math.min(side - 1, Math.floor(x));
	}

	function down(e: PointerEvent) {
		last = null;
		try {
			svg.setPointerCapture(e.pointerId);
		} catch {
			/* synthetic events have no active pointer */
		}
		painting = true;
		paint(e.clientX, e.clientY);
	}
	let painting = false;
	function move(e: PointerEvent) {
		if (painting) paint(e.clientX, e.clientY);
	}
	function up() {
		painting = false;
		last = null;
	}
	function key(e: KeyboardEvent) {
		const [dr, dc] =
			{ ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key] ?? [];
		if (dr !== undefined) {
			const r = Math.min(side - 1, Math.max(0, Math.floor(cursor / side) + dr));
			const c = Math.min(side - 1, Math.max(0, (cursor % side) + dc));
			cursor = r * side + c;
			e.preventDefault();
		} else if (e.key === ' ' || e.key === 'Enter') {
			const next = pixels.slice();
			next[cursor] = next[cursor] > 0 ? 0 : 16;
			onchange(next);
			e.preventDefault();
		}
	}
	let focused = $state(false);
	const lines = $derived(Array.from({ length: side - 1 }, (_, k) => k + 1));
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
<svg
	bind:this={svg}
	class="pad"
	width={size}
	height={size}
	viewBox="0 0 {side} {side}"
	role="application"
	aria-label={label}
	aria-describedby={hintId}
	tabindex="0"
	onpointerdown={down}
	onpointermove={move}
	onpointerup={up}
	onpointercancel={up}
	onkeydown={key}
	onfocus={() => (focused = true)}
	onblur={() => (focused = false)}
>
	<rect class="bg" x="0" y="0" width={side} height={side} />
	{#each pixels as v, i (i)}
		{#if v > 0}
			<rect
				x={i % side}
				y={Math.floor(i / side)}
				width="1.02"
				height="1.02"
				fill="var(--ink)"
				fill-opacity={v / 16}
			/>
		{/if}
	{/each}
	{#each lines as k (k)}
		<line class="grid" x1={k} y1="0" x2={k} y2={side} />
		<line class="grid" x1="0" y1={k} x2={side} y2={k} />
	{/each}
	{#if focused}
		<rect
			class="cursor"
			x={(cursor % side) + 0.07}
			y={Math.floor(cursor / side) + 0.07}
			width="0.86"
			height="0.86"
		/>
	{/if}
</svg>
<span class="sr" aria-live="polite"
	>{focused
		? cellName(Math.floor(cursor / side) + 1, (cursor % side) + 1, pixels[cursor])
		: ''}</span
>
<span id={hintId} class="hint">{hint}</span>

<style>
	.pad {
		display: block;
		touch-action: none;
		cursor: crosshair;
		border-radius: 4px;
		max-width: 100%;
		height: auto;
		aspect-ratio: 1;
	}
	.bg {
		fill: var(--surface);
		stroke: var(--axis);
		stroke-width: 0.1;
	}
	.grid {
		stroke: var(--border);
		stroke-width: 0.025;
	}
	.cursor {
		fill: none;
		stroke: var(--series-1-ink);
		stroke-width: 0.15;
	}
	.pad:focus-visible {
		outline: none;
	}
	.sr {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip-path: inset(50%);
	}
	.hint {
		font-size: 0.8rem;
		color: var(--ink-2);
	}
</style>
