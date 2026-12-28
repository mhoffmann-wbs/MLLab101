<script lang="ts" module>
	/** A little hand-drawn squiggle for the "draw your own" tile. */
	const CUSTOM_THUMB = Array.from({ length: 22 }, (_, i) => {
		const t = i / 21;
		return [1.5 + 7 * t, 5 + 2.5 * Math.sin(t * 2 * Math.PI)];
	});
</script>

<!-- The data shapes as a group of thumbnail radio buttons. -->
<script lang="ts">
	import { makeShape, SHAPE_IDS, type ShapeId } from '#lib/data/shapes.ts';
	import { clusterColor } from './playground.ts';

	let {
		value = $bindable(),
		names,
		label
	}: {
		value: ShapeId;
		names: Record<ShapeId, string>;
		/** Accessible name of the group. */
		label: string;
	} = $props();

	const S = 56;
	/** Thumbnails coloured by the true parts (computed once). */
	const thumbs = SHAPE_IDS.map((id) => {
		const d = makeShape(id, id === 'custom' ? { custom: CUSTOM_THUMB } : {});
		return {
			id,
			pts: d.X.filter((_, i) => i % (d.X.length > 200 ? 2 : 1) === 0).map((p, j) => ({
				x: 2 + (p[0] / 10) * (S - 4),
				y: S - 2 - (p[1] / 10) * (S - 4),
				c: d.truth ? d.truth[j * (d.X.length > 200 ? 2 : 1)] : -2
			}))
		};
	});
	const name = $props.id();
</script>

<div class="shapes" role="radiogroup" aria-label={label}>
	{#each thumbs as t (t.id)}
		<label class="shape" class:on={value === t.id}>
			<input type="radio" {name} value={t.id} bind:group={value} />
			<svg viewBox="0 0 {S} {S}" width={S} height={S} aria-hidden="true">
				{#each t.pts as p, i (i)}
					<circle
						cx={p.x}
						cy={p.y}
						r="1.1"
						style="fill: {p.c === -2 ? 'var(--ink-2)' : clusterColor(p.c)}"
					/>
				{/each}
			</svg>
			<span>{names[t.id]}</span>
		</label>
	{/each}
</div>

<style>
	.shapes {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(84px, 1fr));
		gap: 0.4rem;
	}
	.shape {
		position: relative;
		display: grid;
		justify-items: center;
		gap: 0.15rem;
		padding: 0.35rem 0.2rem 0.3rem;
		border: 1px solid var(--border);
		border-radius: 8px;
		background: var(--surface);
		cursor: pointer;
	}
	.shape.on {
		border-color: var(--accent);
		box-shadow: 0 0 0 1px var(--accent);
		background: color-mix(in srgb, var(--accent) 10%, var(--surface));
	}
	input {
		position: absolute;
		inset: 0;
		opacity: 0;
		margin: 0;
		cursor: pointer;
	}
	.shape:has(input:focus-visible) {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	span {
		font-size: 0.75rem;
		font-weight: 600;
		color: var(--ink-2);
		text-align: center;
		line-height: 1.15;
	}
	.on span {
		color: var(--ink);
	}
</style>
