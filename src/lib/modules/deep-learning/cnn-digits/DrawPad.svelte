<!--
	An 8×8 canvas for pixel values 0-16, like the data. Paint with mouse, finger or pen (the centre
	cell gets full ink and its four neighbours at least half, like a soft pen); keyboard: arrow
	keys move the cursor, Space or Enter toggles the cell between 0 and 16.
-->
<script lang="ts">
	let {
		pixels,
		onchange,
		erase = false,
		label,
		hint,
		cellName,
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
		size?: number;
	} = $props();

	const hintId = $props.id();
	let cursor = $state(0);
	let painting = false;
	let svg: SVGSVGElement;

	function paint(cx: number, cy: number) {
		const r = svg.getBoundingClientRect();
		const col = Math.floor(((cx - r.left) / r.width) * 8);
		const row = Math.floor(((cy - r.top) / r.height) * 8);
		if (col < 0 || col > 7 || row < 0 || row > 7) return;
		const next = pixels.slice();
		const touch = [
			[row, col, 16],
			[row - 1, col, 8],
			[row + 1, col, 8],
			[row, col - 1, 8],
			[row, col + 1, 8]
		];
		for (const [rr, cc, v] of touch) {
			if (rr < 0 || rr > 7 || cc < 0 || cc > 7) continue;
			const i = rr * 8 + cc;
			next[i] = erase ? 0 : Math.max(next[i], v);
		}
		cursor = row * 8 + col;
		onchange(next);
	}

	function down(e: PointerEvent) {
		painting = true;
		try {
			svg.setPointerCapture(e.pointerId);
		} catch {
			/* synthetic events have no active pointer */
		}
		paint(e.clientX, e.clientY);
	}
	function move(e: PointerEvent) {
		if (painting) paint(e.clientX, e.clientY);
	}
	function up() {
		painting = false;
	}
	function key(e: KeyboardEvent) {
		const [dr, dc] =
			{ ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key] ?? [];
		if (dr !== undefined) {
			const r = Math.min(7, Math.max(0, Math.floor(cursor / 8) + dr));
			const c = Math.min(7, Math.max(0, (cursor % 8) + dc));
			cursor = r * 8 + c;
			e.preventDefault();
		} else if (e.key === ' ' || e.key === 'Enter') {
			const next = pixels.slice();
			next[cursor] = next[cursor] > 0 ? 0 : 16;
			onchange(next);
			e.preventDefault();
		}
	}
	let focused = $state(false);
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex, a11y_no_noninteractive_element_interactions -->
<svg
	bind:this={svg}
	class="pad"
	width={size}
	height={size}
	viewBox="0 0 8 8"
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
	<rect class="bg" x="0" y="0" width="8" height="8" />
	{#each pixels as v, i (i)}
		<rect
			x={i % 8}
			y={Math.floor(i / 8)}
			width="1"
			height="1"
			fill="var(--ink)"
			fill-opacity={v / 16}
		/>
	{/each}
	{#each [0, 1, 2, 3, 4, 5, 6] as k (k)}
		<line class="grid" x1={k + 1} y1="0" x2={k + 1} y2="8" />
		<line class="grid" x1="0" y1={k + 1} x2="8" y2={k + 1} />
	{/each}
	{#if focused}
		<rect
			class="cursor"
			x={(cursor % 8) + 0.07}
			y={Math.floor(cursor / 8) + 0.07}
			width="0.86"
			height="0.86"
		/>
	{/if}
</svg>
<span class="sr" aria-live="polite"
	>{focused ? cellName(Math.floor(cursor / 8) + 1, (cursor % 8) + 1, pixels[cursor]) : ''}</span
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
		stroke-width: 0.06;
	}
	.grid {
		stroke: var(--border);
		stroke-width: 0.02;
	}
	.cursor {
		fill: none;
		stroke: var(--series-1-ink);
		stroke-width: 0.12;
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
