<!--
	A row of codes 0, 1, 2, … with one chip per category: drag a chip onto another code, or focus
	it and use the arrow keys, to swap two categories. `order[i]` is the category with code i.
-->
<script lang="ts" generics="T extends string">
	import type { Snippet } from 'svelte';
	import { flip } from 'svelte/animate';

	let {
		order = $bindable(),
		name,
		codeLabel,
		chipLabel,
		marker
	}: {
		order: T[];
		name: (c: T) => string;
		/** Text above slot i, e.g. "code 2". */
		codeLabel: (i: number) => string;
		/** Accessible name of a chip with its current code. */
		chipLabel: (c: T, code: number) => string;
		/** Optional symbol drawn before the name. */
		marker?: Snippet<[T]>;
	} = $props();

	let slots = $state<HTMLDivElement>();
	let dragging = $state<T | null>(null);

	function moveTo(c: T, to: number) {
		const from = order.indexOf(c);
		if (to === from || to < 0 || to >= order.length) return;
		const next = order.slice();
		[next[from], next[to]] = [next[to], next[from]];
		order = next;
	}
	function onDrag(e: PointerEvent, c: T) {
		if (dragging !== c || !slots) return;
		const box = slots.getBoundingClientRect();
		const k = Math.floor(((e.clientX - box.left) / box.width) * order.length);
		moveTo(c, Math.min(order.length - 1, Math.max(0, k)));
	}
	function onKey(e: KeyboardEvent, c: T) {
		const i = order.indexOf(c);
		if (e.key === 'ArrowRight' || e.key === 'ArrowUp') moveTo(c, i + 1);
		else if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') moveTo(c, i - 1);
		else return;
		e.preventDefault();
	}
</script>

<div class="wrap" style:--n={order.length}>
	<div class="codes" aria-hidden="true">
		{#each order.map((_, i) => i) as i (i)}<span>{codeLabel(i)}</span>{/each}
	</div>
	<div class="slots" bind:this={slots}>
		{#each order as c, i (c)}
			<button
				type="button"
				class="chip"
				class:dragging={dragging === c}
				animate:flip={{ duration: 160 }}
				aria-label={chipLabel(c, i)}
				onpointerdown={(e) => {
					try {
						(e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
					} catch {
						// synthetic pointers can't be captured
					}
					dragging = c;
				}}
				onpointermove={(e) => onDrag(e, c)}
				onpointerup={() => (dragging = null)}
				onpointercancel={() => (dragging = null)}
				onkeydown={(e) => onKey(e, c)}
			>
				{@render marker?.(c)}
				{name(c)}
			</button>
		{/each}
	</div>
</div>

<style>
	.wrap {
		display: grid;
		gap: 0.2rem;
		max-width: min(100%, calc(var(--n) * 8.5rem));
	}
	.codes,
	.slots {
		display: grid;
		grid-template-columns: repeat(var(--n), minmax(0, 1fr));
		gap: 0.4rem;
	}
	.codes span {
		text-align: center;
		font-size: 0.8rem;
		color: var(--ink-2);
		font-variant-numeric: tabular-nums;
		white-space: nowrap;
		overflow: hidden;
	}
	.chip {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 0.35rem;
		padding: 0.45rem 0.3rem;
		border: 1px solid var(--axis);
		border-radius: 8px;
		background: var(--surface-2);
		color: var(--ink);
		font: inherit;
		font-size: 0.9rem;
		font-weight: 600;
		cursor: grab;
		touch-action: none;
		user-select: none;
		min-width: 0;
		white-space: nowrap;
	}
	.chip:hover,
	.chip:focus-visible,
	.chip.dragging {
		border-color: var(--ink);
	}
	.chip.dragging {
		cursor: grabbing;
	}
</style>
